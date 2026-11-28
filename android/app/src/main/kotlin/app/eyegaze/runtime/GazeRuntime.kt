package app.eyegaze.runtime

import android.content.Context
import android.os.Build
import android.view.WindowManager
import app.eyegaze.domain.bundle.VerifiedBundle
import app.eyegaze.domain.gaze.GazeEstimator
import app.eyegaze.domain.gaze.ScreenMapper
import app.eyegaze.domain.gaze.UncalibratedMapper
import app.eyegaze.domain.geometry.ScreenGeometry
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.FramePipeline
import app.eyegaze.domain.pipeline.GazeFrame
import app.eyegaze.domain.preprocess.Preprocessor
import app.eyegaze.ml.AssetBundleSource
import app.eyegaze.ml.LiteRtGazeModel
import app.eyegaze.ml.MediaPipeFaceLandmarker
import dagger.hilt.android.qualifiers.ApplicationContext
import java.io.Closeable
import javax.inject.Inject
import javax.inject.Singleton

/** Static facts about the loaded model and screen. */
data class RuntimeInfo(
    val modelRun: String,
    val modelEpoch: Int,
    val modelSha256: String,
    val specSha256: String,
    val accelerator: String,
    val screen: ScreenGeometry,
) {
    /** Screen pixels per cm, to draw the predicted uncertainty at its physical size. */
    val pxPerCm: Double get() = (screen.pxPerCmX + screen.pxPerCmY) / 2.0
}

/**
 * The perception pipeline (landmarks → gaze + uncertainty), shared by every screen so the model is loaded
 * once. [process] runs on the camera thread; [setMapper] may be called from any thread.
 */
interface GazeRuntime : Closeable {
    val info: RuntimeInfo

    fun process(frame: CameraFrame): GazeFrame

    fun setMapper(mapper: ScreenMapper)
}

fun interface GazeRuntimeFactory {
    /** Builds the runtime; throws [app.eyegaze.domain.bundle.BundleException] when no valid model is installed. */
    fun create(): GazeRuntime
}

/** Gives screens the shared runtime. */
fun interface RuntimeProvider {
    fun get(): GazeRuntime
}

/** Lazily creates the single runtime for the app's lifetime (a failed creation is retried on the next call). */
@Singleton
class GazeRuntimeHolder
    @Inject
    constructor(
        private val factory: GazeRuntimeFactory,
    ) : RuntimeProvider {
        @Volatile private var runtime: GazeRuntime? = null

        override fun get(): GazeRuntime =
            runtime ?: synchronized(this) { runtime ?: factory.create().also { runtime = it } }
    }

/** Physical screen layout of this device, from the window size and the display's real pixel density. */
class ScreenGeometryProvider
    @Inject
    constructor(
        @ApplicationContext private val context: Context,
    ) {
        fun current(): ScreenGeometry {
            val metrics = context.resources.displayMetrics
            val (width, height) =
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    val bounds = context.getSystemService(WindowManager::class.java).maximumWindowMetrics.bounds
                    bounds.width() to bounds.height()
                } else {
                    metrics.widthPixels to metrics.heightPixels
                }
            return ScreenGeometry.fromDpi(width, height, metrics.xdpi.toDouble(), metrics.ydpi.toDouble())
        }
    }

class DefaultGazeRuntimeFactory
    @Inject
    constructor(
        @ApplicationContext private val context: Context,
        private val screen: ScreenGeometryProvider,
    ) : GazeRuntimeFactory {
        override fun create(): GazeRuntime =
            PipelineRuntime(context, AssetBundleSource(context.assets).load(), screen.current())
    }

private class PipelineRuntime(
    context: Context,
    bundle: VerifiedBundle,
    screen: ScreenGeometry,
) : GazeRuntime {
    private val model = LiteRtGazeModel.create(bundle.modelBytes, bundle.spec, bundle.card.embeddingDim)
    private val landmarker = MediaPipeFaceLandmarker(context)
    private val pipeline =
        FramePipeline(
            landmarker = landmarker,
            estimator = GazeEstimator(Preprocessor(bundle.spec), model, UncalibratedMapper(screen)),
        )
    private val lock = Any()
    private var closed = false

    override val info =
        RuntimeInfo(
            modelRun = bundle.card.sourceRun,
            modelEpoch = bundle.card.sourceEpoch,
            modelSha256 = bundle.card.modelSha256,
            specSha256 = bundle.card.specSha256,
            accelerator = model.accelerator.name,
            screen = screen,
        )

    override fun process(frame: CameraFrame): GazeFrame =
        synchronized(lock) {
            check(!closed) { "Runtime closed" }
            pipeline.process(frame)
        }

    override fun setMapper(mapper: ScreenMapper) = synchronized(lock) { pipeline.mapper = mapper }

    override fun close() =
        synchronized(lock) {
            if (!closed) {
                closed = true
                landmarker.close()
                model.close()
            }
        }
}
