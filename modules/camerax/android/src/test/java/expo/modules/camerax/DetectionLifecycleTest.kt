package expo.modules.camerax

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class DetectionLifecycleTest {

    private fun waitForStop(lifecycle: DetectionLifecycle) {
        assertTrue(lifecycle.executor.awaitTermination(5, TimeUnit.SECONDS))
    }

    @Test
    fun testRepeatedEntryAndExit() {
        val created = AtomicInteger(0)
        val closed = AtomicInteger(0)
        val lifecycle = DetectionLifecycle({ created.incrementAndGet() }, { closed.incrementAndGet() })

        lifecycle.start()
        repeat(20) {
            lifecycle.stop()
            assertTrue(lifecycle.restart())
        }
        lifecycle.stop()
        waitForStop(lifecycle)

        assertEquals(21, created.get())
        assertEquals(21, closed.get())
    }

    @Test
    fun testCleanupWaitsForRunningFrame() {
        val frameRunning = AtomicBoolean(false)
        val closedDuringFrame = AtomicBoolean(false)
        val lifecycle = DetectionLifecycle({}, { closedDuringFrame.set(frameRunning.get()) })

        lifecycle.start()
        lifecycle.executor.execute {
            frameRunning.set(true)
            Thread.sleep(200)
            frameRunning.set(false)
        }
        lifecycle.stop()
        waitForStop(lifecycle)

        assertFalse(closedDuringFrame.get())
    }

    @Test
    fun testRestartWaitsForOldCleanup() {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val lifecycle = DetectionLifecycle(
            { events.add("create") },
            {
                Thread.sleep(200)
                events.add("close")
            }
        )

        lifecycle.start()
        lifecycle.stop()
        lifecycle.restart()
        lifecycle.stop()
        waitForStop(lifecycle)

        assertEquals(listOf("create", "close", "create", "close"), events)
    }

    @Test
    fun testStopTwiceClosesOnce() {
        val closed = AtomicInteger(0)
        val lifecycle = DetectionLifecycle({}, { closed.incrementAndGet() })

        lifecycle.start()
        lifecycle.stop()
        lifecycle.stop()
        waitForStop(lifecycle)

        assertEquals(1, closed.get())
    }

    @Test
    fun testRestartWithoutStopDoesNothing() {
        val created = AtomicInteger(0)
        val lifecycle = DetectionLifecycle({ created.incrementAndGet() }, {})

        lifecycle.start()
        assertFalse(lifecycle.restart())
        lifecycle.stop()
        waitForStop(lifecycle)

        assertEquals(1, created.get())
    }
}