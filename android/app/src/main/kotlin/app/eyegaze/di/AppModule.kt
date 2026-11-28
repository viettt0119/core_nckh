package app.eyegaze.di

import android.content.Context
import android.util.Log
import app.eyegaze.aac.AacOutput
import app.eyegaze.aac.AssetBoardSource
import app.eyegaze.aac.BoardSource
import app.eyegaze.aac.DeviceAacOutput
import app.eyegaze.calibration.ActiveCalibration
import app.eyegaze.calibration.CalibrationState
import app.eyegaze.data.JsonProfileStore
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.domain.profile.ProfileStore
import app.eyegaze.runtime.DefaultGazeRuntimeFactory
import app.eyegaze.runtime.GazeRuntimeFactory
import app.eyegaze.runtime.GazeRuntimeHolder
import app.eyegaze.runtime.RuntimeProvider
import dagger.Binds
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.android.qualifiers.ApplicationContext
import dagger.hilt.components.SingletonComponent
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import java.io.File
import javax.inject.Qualifier
import javax.inject.Singleton

@Qualifier
@Retention(AnnotationRetention.BINARY)
annotation class DefaultDispatcher

@Qualifier
@Retention(AnnotationRetention.BINARY)
annotation class IoDispatcher

@Module
@InstallIn(SingletonComponent::class)
abstract class AppModule {
    @Binds
    abstract fun gazeRuntimeFactory(impl: DefaultGazeRuntimeFactory): GazeRuntimeFactory

    @Binds
    abstract fun runtimeProvider(impl: GazeRuntimeHolder): RuntimeProvider

    @Binds
    abstract fun boardSource(impl: AssetBoardSource): BoardSource

    @Binds
    abstract fun aacOutput(impl: DeviceAacOutput): AacOutput

    @Binds
    abstract fun calibrationState(impl: ActiveCalibration): CalibrationState

    companion object {
        @Provides
        @DefaultDispatcher
        fun defaultDispatcher(): CoroutineDispatcher = Dispatchers.Default

        @Provides
        @IoDispatcher
        fun ioDispatcher(): CoroutineDispatcher = Dispatchers.IO

        @Provides
        @Singleton
        fun profileStore(
            @ApplicationContext context: Context,
        ): ProfileStore =
            JsonProfileStore(File(context.filesDir, "profiles"), onRecovered = {
                Log.w("Profiles", "Unreadable profile file moved to $it")
            })

        @Provides
        @Singleton
        fun profileService(store: ProfileStore): ProfileService = ProfileService(store)
    }
}
