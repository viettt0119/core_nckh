package app.eyegaze.di

import app.eyegaze.aac.AacOutput
import app.eyegaze.aac.AssetBoardSource
import app.eyegaze.aac.BoardSource
import app.eyegaze.aac.DeviceAacOutput
import app.eyegaze.runtime.DefaultGazeRuntimeFactory
import app.eyegaze.runtime.GazeRuntimeFactory
import dagger.Binds
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import javax.inject.Qualifier

@Qualifier
@Retention(AnnotationRetention.BINARY)
annotation class DefaultDispatcher

@Module
@InstallIn(SingletonComponent::class)
abstract class AppModule {
    @Binds
    abstract fun gazeRuntimeFactory(impl: DefaultGazeRuntimeFactory): GazeRuntimeFactory

    @Binds
    abstract fun boardSource(impl: AssetBoardSource): BoardSource

    @Binds
    abstract fun aacOutput(impl: DeviceAacOutput): AacOutput

    companion object {
        @Provides
        @DefaultDispatcher
        fun defaultDispatcher(): CoroutineDispatcher = Dispatchers.Default
    }
}
