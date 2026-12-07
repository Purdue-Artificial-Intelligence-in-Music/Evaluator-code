package expo.modules.camerax

import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class DetectionLifecycle(
    private val createTools: () -> Unit,
    private val closeTools: () -> Unit
) {
    var executor: ExecutorService = Executors.newSingleThreadExecutor()
        private set

    fun start() {
        executor.execute { createTools() }
    }

    fun stop() {
        if (executor.isShutdown) return
        executor.execute { closeTools() }
        executor.shutdown()
    }

    fun restart(): Boolean {
        if (!executor.isShutdown) return false
        val oldExecutor = executor
        executor = Executors.newSingleThreadExecutor()
        executor.execute {
            oldExecutor.awaitTermination(5, TimeUnit.SECONDS)
            createTools()
        }
        return true
    }
}