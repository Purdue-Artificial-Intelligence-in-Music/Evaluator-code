package expo.modules.camerax

import android.content.Context
import android.content.pm.ApplicationInfo
import android.os.Build
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.SystemClock
import android.util.Log
// import android.graphics.PointF
// import android.gesture.OrientedBoundingBox
// import com.google.android.gms.tasks.Task
// import com.google.android.gms.tflite.java.TfLite
// import org.tensorflow.lite.InterpreterApi
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.CastOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.util.concurrent.CountDownLatch
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import com.qualcomm.qti.QnnDelegate
import com.qualcomm.qti.QnnDelegate.Options.BackendType
import java.io.File
import kotlin.math.*
import android.graphics.Typeface
import java.nio.ByteBuffer


class Detector (
    private val context: Context,
    private val listener: DetectorListener? = null,
    private val modelAsset: String = DEFAULT_MODEL_ASSET,
    // Converts raw model outputs into a ViolinDetection; swap this when the model changes.
    private val parser: ModelOutputParser = LegacyObbParser(),
    // Places the frame inside the model input; LEGACY_STRETCH matches try.tflite.
    private val preprocessor: FramePreprocessor = FramePreprocessor()
){

    private var interpreter: Interpreter
    // Delegate owned by the active interpreter (QNN or GPU); null on CPU. Closed after the interpreter.
    private var activeDelegate: AutoCloseable? = null
    /** Which runtime passed startup validation; for logging and diagnostics. */
    internal var activeDelegateKind: DelegateKind = DelegateKind.CPU
        private set
    // Declared before init so they are ready if initialization ever needs them.
    // interpreterLock guards interpreter/activeDelegate swaps (runtime CPU fallback, close).
    private val runtimeGuard = RuntimeOutputGuard()
    private val interpreterLock = Any()
    @Volatile private var closed = false

    private var tensorWidth = 0
    private var tensorHeight = 0
    val modelReadyLatch = CountDownLatch(1)
    private var bowRepeat = 0
    private var stringRepeat = 0
    private var bowPoints: List<Point>? = null
    private var stringPoints: List<Point>? = null
    private val MAX_QUEUE_SIZE = 60
    private val MAX_Y_DELTA_THRESHOLD = 3
    private val MAX_BOW_DIST_THRESHOLD = 5
    private var ogWidth: Int = 0
    private var ogHeight: Int = 0

    // flexibility of angle relative to 90 degrees
    // use 15 as default, and receive input (range 0-90) from the frontend
    private var maxAngle: Int = 20

    //Heaps for yDelta calculation
    private var lowerHeap = java.util.PriorityQueue<Double>(compareByDescending { it })
    private var upperHeap = java.util.PriorityQueue<Double>()

    private val deltaQueue = ArrayDeque<Double>() // MAX_QUEUE_SIZE

    public fun resetHeaps() {
        lowerHeap = java.util.PriorityQueue<Double>(compareByDescending { it })
        upperHeap = java.util.PriorityQueue<Double>()
    }
    private fun addDelta(value: Double) {
        if (lowerHeap.isEmpty() || value <= lowerHeap.peek()) {
            lowerHeap.add(value)
        } else {
            upperHeap.add(value)
        }
        rebalanceHeaps()
    }

    private fun removeDelta(value: Double) {
        if (!lowerHeap.remove(value)) {
            upperHeap.remove(value)
        }
        rebalanceHeaps()
    }

    private fun rebalanceHeaps() {
        when {
            lowerHeap.size > upperHeap.size + 1 ->
                upperHeap.add(lowerHeap.poll())

            upperHeap.size > lowerHeap.size ->
                lowerHeap.add(upperHeap.poll())
        }
    }

    private fun currentMedian(): Double {
        return if (lowerHeap.size == upperHeap.size) {
            (lowerHeap.peek() + upperHeap.peek()) / 2.0
        } else {
            lowerHeap.peek()
        }
    }

    // add setter for MaxAngle
    fun setMaxAngle(angle: Int) {
        maxAngle = angle.coerceIn(0, 90)
    }


    private val imageProcessor = ImageProcessor.Builder()
        .add(NormalizeOp(INPUT_MEAN, INPUT_STANDARD_DEVIATION))
        .add(CastOp(INPUT_IMAGE_TYPE))
        .build()
    private fun nativeLibDir(): String = context.applicationInfo.nativeLibraryDir
    private fun tryLoadQnnAndPickSkelDir(): String? {
        val mustLoad = listOf("QnnSystem", "QnnHtp", "QnnHtpPrepare")
        for (name in mustLoad) {
            try { System.loadLibrary(name) }
            catch (e: UnsatisfiedLinkError) {
                Log.w(TAG, "QNN: failed to load $name: ${e.message}. nativeLibDir=${nativeLibDir()}")
                return null
            }
        }
        val base = nativeLibDir()
        val skels = listOf(
            "libQnnHtpV79Skel.so",
            "libQnnHtpV75Skel.so",
            "libQnnHtpV73Skel.so",
            "libQnnHtpV69Skel.so"
        )
        val chosen = skels.firstOrNull { File("$base/$it").exists() }
        if (chosen == null) {
            Log.w(TAG, "QNN: no HTP skel found under $base")
            return null
        }
        Log.i(TAG, "QNN: using skel=$chosen in $base")
        return base
    }

    companion object {
        private const val TAG = "CheckDel"
        private const val FORCE_BAD_GPU_PROP = "debug.violin.force_bad_gpu"
        // Upper bound on waiting for hotplugged cores before priming the CPU runtime.
        private const val CPU_ONLINE_WAIT_MS = 1000L
        const val DEFAULT_MODEL_ASSET = "try.tflite" // <-- set your model file name here
        private const val INPUT_MEAN = 0f
        private const val INPUT_STANDARD_DEVIATION = 255f
        private val INPUT_IMAGE_TYPE = DataType.FLOAT32
        private val OUTPUT_IMAGE_TYPE = DataType.FLOAT32

        // classify(), OverlayView and Profile still expect box points in a 0..640 space
        // on both axes, so normalized detections are scaled back by this factor.
        private const val LEGACY_POINT_SCALE = 640.0
    }

    init {
        interpreter = createInterpreterWithFallbacks(context)

        // Cache input tensor shape (NHWC or NCHW). Output layout is the parser's concern.
        val inputShape = interpreter.getInputTensor(0)?.shape()

        if (inputShape != null && inputShape.size >= 4) {
            if (inputShape[1] == 3) {           // NCHW: [1,3,H,W]
                tensorWidth = inputShape[3]
                tensorHeight = inputShape[2]
            } else {                            // NHWC: [1,H,W,3]
                tensorWidth = inputShape[2]
                tensorHeight = inputShape[1]
            }
        }

        modelReadyLatch.countDown()
    }
    // An interpreter plus the delegate it owns, so a rejected candidate can be fully released.
    private class InterpreterHandle(val interpreter: Interpreter, val delegate: AutoCloseable?) {
        fun close() {
            try { interpreter.close() } catch (_: Throwable) {}
            try { delegate?.close() } catch (_: Throwable) {}
        }
    }

    /**
     * Picks QNN (Qualcomm only) → GPU FP32 → CPU/XNNPACK. Each accelerated interpreter must pass a
     * startup probe (finite, non-zero, non-constant output that changes with the input), otherwise
     * it is closed and the next one is tried. See review doc §7.4/§7.5 (task 3P).
     */
    private fun createInterpreterWithFallbacks(context: Context): Interpreter {
        // use the correct TFLite FileUtil and cast to ByteBuffer to solve ambiguity
        val modelBuffer: ByteBuffer = FileUtil.loadMappedFile(context, modelAsset)

        // Build and run the CPU interpreter first. TFLite's cpuinfo (used by XNNPACK and ruy) reads the
        // CPU topology once per process. On Exynos 9810 the big cores are hotplugged during the GPU
        // kernel compile; a snapshot taken then is inconsistent and ruy segfaults on the first CPU
        // inference (null cpuinfo_get_processor() in ruy CpuInfo::Initialize). So take the snapshot
        // now, with all cores online, and reuse this interpreter as the fallback.
        val primedCpu = primeCpuRuntime(modelBuffer)

        val candidates = mutableListOf<BackendCandidate<InterpreterHandle>>()

        // 1) Qualcomm NPU (QNN/HTP), only on Qualcomm SoCs. On Exynos the bundled HTP skel
        //    still loads and the half-failed attempt preceded the broken GPU output.
        if (isQualcommDevice()) {
            candidates += BackendCandidate(DelegateKind.QNN, create = { createQnnHandle(modelBuffer) },
                validate = ::probeOutputs, release = { it.close() })
        } else {
            Log.i(TAG, "QNN: skipped, not a Qualcomm SoC (${socDescription()})")
        }

        // 2) GPU in full precision (FP16 produced zeros/NaN on Mali-G72). Tried regardless of the
        //    CompatibilityList allowlist, since it may exclude devices (e.g. A36 / Adreno 710) that work.
        //    Note: on Mali-G72 (r19p0) the outcome differs between delegate instances with identical
        //    options (NaN, zeros, input-independent or valid), so the probe below is what decides.
        candidates += BackendCandidate(DelegateKind.GPU, create = { createGpuHandle(modelBuffer) },
            validate = { handle ->
                val result = probeOutputs(handle)
                if (result.isValid && isForceBadGpuEnabled()) {
                    OutputValidator.Result.Invalid("forced by $FORCE_BAD_GPU_PROP")
                } else result
            },
            release = { it.close() })

        // 3) CPU reference / last resort: the interpreter primed above, or a new one if priming failed.
        candidates += BackendCandidate(DelegateKind.CPU,
            create = { primedCpu?.handle ?: createCpuHandle(modelBuffer) },
            validate = { handle -> if (handle === primedCpu?.handle) primedCpu.validation else probeOutputs(handle) },
            release = { it.close() })

        val selected = selectBackend(candidates)
        val line = selected.summary()
        if (selected.validation.isValid) Log.i(TAG, line) else Log.w(TAG, line)
        if (selected.kind != DelegateKind.CPU) primedCpu?.handle?.close()

        activeDelegate = selected.backend.delegate
        activeDelegateKind = selected.kind
        return selected.backend.interpreter
    }

    private class PrimedCpu(val handle: InterpreterHandle, val validation: OutputValidator.Result)

    /** Creates the CPU interpreter and runs the probe on it once every possible CPU is online. Null if that fails. */
    private fun primeCpuRuntime(modelBuffer: ByteBuffer): PrimedCpu? {
        val waitStart = SystemClock.uptimeMillis()
        val allOnline = waitForAllCpusOnline(CPU_ONLINE_WAIT_MS)
        val waited = SystemClock.uptimeMillis() - waitStart
        val before = cpuOnlineState()
        return try {
            val handle = createCpuHandle(modelBuffer)
            val validation = probeOutputs(handle)
            val after = cpuOnlineState()
            val msg = "CPU runtime primed (waited ${waited}ms, cpus online before=$before after=$after, possible=${readSysCpu("possible")})"
            if (allOnline && before == after) Log.i(TAG, msg) else Log.w(TAG, "$msg: some cores were offline")
            PrimedCpu(handle, validation)
        } catch (t: Throwable) {
            Log.w(TAG, "CPU priming failed: ${t.message}")
            null
        }
    }

    // Polls sysfs until online == possible; returns false on timeout (or if sysfs can't be read).
    private fun waitForAllCpusOnline(timeoutMs: Long): Boolean {
        val deadline = SystemClock.uptimeMillis() + timeoutMs
        while (true) {
            val possible = readSysCpu("possible")
            val online = readSysCpu("online")
            if (possible == null || online == null) return false
            if (CpuTopology.allPossibleOnline(possible, online)) return true
            if (SystemClock.uptimeMillis() >= deadline) return false
            Thread.sleep(5)
        }
    }

    private fun cpuOnlineState(): String? = readSysCpu("online")

    private fun readSysCpu(name: String): String? = try {
        File("/sys/devices/system/cpu/$name").readText().trim()
    } catch (_: Throwable) {
        null
    }

    private fun createQnnHandle(modelBuffer: ByteBuffer): InterpreterHandle {
        val skelDir = tryLoadQnnAndPickSkelDir() ?: throw IllegalStateException("QNN libraries or HTP skel unavailable")
        val qOpts = QnnDelegate.Options().apply {
            setBackendType(BackendType.HTP_BACKEND)
            setSkelLibraryDir(skelDir)
        }
        val delegate = QnnDelegate(qOpts)
        try {
            Log.i(TAG, "Trying Qualcomm QNN delegate...")
            val interp = Interpreter(modelBuffer, Interpreter.Options().addDelegate(delegate))
            return InterpreterHandle(interp, delegate)
        } catch (t: Throwable) {
            try { delegate.close() } catch (_: Throwable) {}
            throw t
        }
    }

    private fun createGpuHandle(modelBuffer: ByteBuffer): InterpreterHandle {
        val cl = CompatibilityList()
        val compat = cl.isDelegateSupportedOnThisDevice
        val delegateOptions = if (compat) cl.bestOptionsForThisDevice else GpuDelegate.Options()
        delegateOptions.setPrecisionLossAllowed(false)
        cl.close()
        val delegate = GpuDelegate(delegateOptions)
        try {
            Log.i(TAG, "Trying TFLite GPU delegate (compat=$compat, precisionLossAllowed=false, " +
                "thread=${Thread.currentThread().name})...")
            val interp = Interpreter(modelBuffer, Interpreter.Options().addDelegate(delegate))
            return InterpreterHandle(interp, delegate)
        } catch (t: Throwable) {
            try { delegate.close() } catch (_: Throwable) {}
            throw t
        }
    }

    private fun createCpuHandle(modelBuffer: ByteBuffer): InterpreterHandle {
        val cpuOptions = Interpreter.Options()
        try { cpuOptions.setUseXNNPACK(true) } catch (_: Throwable) {}
        cpuOptions.setNumThreads(4)
        return InterpreterHandle(Interpreter(modelBuffer, cpuOptions), null)
    }

    /** Runs two different synthetic inputs through [handle] and validates the outputs. */
    private fun probeOutputs(handle: InterpreterHandle): OutputValidator.Result {
        val interp = handle.interpreter
        val input = interp.getInputTensor(0)
        if (input.dataType() != DataType.FLOAT32) {
            return OutputValidator.Result.Invalid("unsupported probe input type ${input.dataType()}")
        }
        val count = input.numElements()
        val t0 = SystemClock.uptimeMillis()
        // Two deterministic patterns in the 0..1 range the real normalized frames use.
        val first = runProbe(interp, count) { i -> (i % 255) / 254f }
        val second = runProbe(interp, count) { i -> ((i * 7 + 101) % 251) / 250f }
        val result = OutputValidator.validateProbe(first, second)
        Log.i(TAG, "Probe took ${SystemClock.uptimeMillis() - t0}ms: $result")
        return result
    }

    private fun runProbe(interp: Interpreter, count: Int, value: (Int) -> Float): List<FloatArray> {
        val input = ByteBuffer.allocateDirect(count * 4).order(java.nio.ByteOrder.nativeOrder())
        for (i in 0 until count) input.putFloat(value(i))
        input.rewind()
        val outputs = (0 until interp.outputTensorCount).associateWith { i ->
            TensorBuffer.createFixedSize(interp.getOutputTensor(i).shape(), OUTPUT_IMAGE_TYPE)
        }
        interp.runForMultipleInputsOutputs(arrayOf<Any>(input), outputs.mapValues { it.value.buffer })
        return (0 until interp.outputTensorCount).map { outputs.getValue(it).floatArray }
    }

    private fun isQualcommDevice(): Boolean = SocDetector.isQualcomm(
        socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else null,
        hardware = Build.HARDWARE,
        board = Build.BOARD,
        boardPlatform = systemProperty("ro.board.platform")
    )

    private fun socDescription(): String {
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}, " else ""
        return "${soc}hardware=${Build.HARDWARE}, board=${Build.BOARD}, platform=${systemProperty("ro.board.platform")}"
    }

    // Debug builds only: `adb shell setprop debug.violin.force_bad_gpu 1` rejects the GPU probe to test CPU fallback.
    private fun isForceBadGpuEnabled(): Boolean = isDebugPropEnabled(FORCE_BAD_GPU_PROP)

    private fun isDebugPropEnabled(prop: String): Boolean {
        val debuggable = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        return debuggable && systemProperty(prop) == "1"
    }

    private fun systemProperty(name: String): String? = try {
        val clazz = Class.forName("android.os.SystemProperties")
        (clazz.getMethod("get", String::class.java).invoke(null, name) as? String)?.takeIf { it.isNotEmpty() }
    } catch (_: Throwable) {
        null
    }

    /** True if this frame's accelerated output is usable; switches to CPU after repeated invalid frames. */
    private fun runtimeGuardAccepts(outputs: List<FloatArray>): Boolean {
        return when (runtimeGuard.check(outputs)) {
            RuntimeOutputGuard.Decision.ACCEPT -> true
            RuntimeOutputGuard.Decision.DROP -> {
                Log.w(TAG, "Dropping invalid ${activeDelegateKind.label} frame " +
                    "(${runtimeGuard.consecutiveInvalid} in a row): ${runtimeGuard.lastFailure}")
                false
            }
            RuntimeOutputGuard.Decision.FALLBACK_TO_CPU -> {
                switchToCpu("${runtimeGuard.consecutiveInvalid} invalid frames in a row, last ${runtimeGuard.lastFailure}")
                false
            }
        }
    }

    // Called on the inference thread; the next frame then runs on CPU.
    private fun switchToCpu(reason: String) {
        val previous = activeDelegateKind
        val cpu = try {
            createCpuHandle(FileUtil.loadMappedFile(context, modelAsset))
        } catch (t: Throwable) {
            Log.e(TAG, "Runtime fallback to CPU failed, staying on ${previous.label}: ${t.message}")
            return
        }
        synchronized(interpreterLock) {
            if (closed) { cpu.close(); return }
            val oldInterpreter = interpreter
            val oldDelegate = activeDelegate
            interpreter = cpu.interpreter
            activeDelegate = null
            activeDelegateKind = DelegateKind.CPU
            try { oldInterpreter.close() } catch (_: Throwable) {}
            try { oldDelegate?.close() } catch (_: Throwable) {}
        }
        Log.w(TAG, "Active delegate: ${DelegateKind.CPU.label} (runtime fallback from ${previous.label}: $reason)")
    }

    fun close() {
        synchronized(interpreterLock) {
            closed = true
            try { interpreter.close() } catch (_: Throwable) {}
            try { activeDelegate?.close() } catch (_: Throwable) {}
            activeDelegate = null
        }
    }
    data class YoloResults(
        var bowResults: MutableList<Point>?,
        var stringResults: MutableList<Point>?
    )

    data class Point(
        var x: Double,
        var y: Double
    )


    fun detect(frame: Bitmap, sourceWidth: Int = 1, sourceHeight: Int = 1): YoloResults {
        val results = YoloResults(null, null)

        if (tensorWidth == 0 || tensorHeight == 0 || interpreter.outputTensorCount == 0) {
            Log.e(TAG, "MODEL ERROR: invalid tensor shapes")
            return results
        }

        // Resize → place in model input → normalize → cast
        val plan = preprocessor.plan(frame.width, frame.height, tensorWidth, tensorHeight)
        val resizedNew = Bitmap.createScaledBitmap(frame, plan.contentWidth, plan.contentHeight, false)
        val padded = Bitmap.createBitmap(tensorWidth, tensorHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(padded)
        canvas.drawBitmap(resizedNew, plan.padX.toFloat(), plan.padY.toFloat(), null)

        val tensorImage = TensorImage(INPUT_IMAGE_TYPE).also { it.load(padded) }
        val processed = imageProcessor.process(tensorImage)
        val imageBuffer = processed.buffer

        // One output buffer per output tensor, sized from the interpreter's own shapes
        val outputBuffers = (0 until interpreter.outputTensorCount).associateWith { i ->
            TensorBuffer.createFixedSize(interpreter.getOutputTensor(i).shape(), OUTPUT_IMAGE_TYPE)
        }

        // Inference
        val t0 = SystemClock.uptimeMillis()
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(imageBuffer), outputBuffers.mapValues { it.value.buffer })
        val inferMs = SystemClock.uptimeMillis() - t0
        Log.i("Time Comparing", "Bow YOLO: inference ${inferMs}ms")

        val outputs = outputBuffers.mapValues { (i, buffer) ->
            OutputTensor(interpreter.getOutputTensor(i).shape(), buffer.floatArray)
        }
        // Accelerated delegates passed the startup probe on the creating thread; keep checking on
        // the camera thread. Invalid output is never parsed, so it can't become fake boxes.
        if (activeDelegateKind != DelegateKind.CPU && !runtimeGuardAccepts(outputs.values.map { it.data })) {
            listener?.noDetect()
            return results
        }
        val detection = try {
            parser.parse(outputs, plan.letterbox)
        } catch (e: IllegalArgumentException) {
            Log.e(TAG, "MODEL ERROR: ${e.message}")
            return results
        }

        results.bowResults = detection.bow?.toLegacyPoints()
        results.stringResults = detection.strings?.let { sortStringPoints(it.toLegacyPoints()) }

        if (results.bowResults == null && results.stringResults == null) {
            listener?.noDetect()
        } else {
            listener?.detected(results, frame.width, frame.height)
        }
        return results
    }


    fun drawPointsOnBitmap(
        bitmap: Bitmap,
        points: YoloResults,
        classification: Int?,
        angle: Int?
    ): Bitmap {
        val canvas = Canvas(bitmap)

        // Determine if there's an issue with classification or angle
        // 0 = correct, anything else is an issue
        val height = BowHeight.fromCode(classification)
        val angleResult = BowAngle.fromCode(angle)

        val positionMessage = BowFeedback.heightInstruction(height)
        val angleMessage = BowFeedback.angleInstruction(angleResult)

        val hasIssue = (classification != null && height != BowHeight.GOOD) ||
                angleResult == BowAngle.TOO_ANGLED

        // Choose colors based on classification
        val boxColor = if (hasIssue) Color.rgb(255, 140, 0) else Color.BLUE // Orange or Blue

        val paint = Paint().apply {
            color = boxColor
            style = Paint.Style.STROKE
            strokeWidth = 8f
            isAntiAlias = true
        }
        val scaleX = 720f * 1.5f
        val scaleY = 1280f * 1.5f

        // Draw string box (rectangle)
        if (points.stringResults != null && points.stringResults!!.size >= 4) {
            val stringBox = points.stringResults!!
            // Draw four lines connecting the corners
            canvas.drawLine(
                stringBox[0].x.toFloat()/640f * scaleX, stringBox[0].y.toFloat()/640f * scaleY,
                stringBox[1].x.toFloat()/640f * scaleX, stringBox[1].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                stringBox[1].x.toFloat()/640f * scaleX, stringBox[1].y.toFloat()/640f * scaleY,
                stringBox[2].x.toFloat()/640f * scaleX, stringBox[2].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                stringBox[2].x.toFloat()/640f * scaleX, stringBox[2].y.toFloat()/640f * scaleY,
                stringBox[3].x.toFloat()/640f * scaleX, stringBox[3].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                stringBox[3].x.toFloat()/640f * scaleX, stringBox[3].y.toFloat()/640f * scaleY,
                stringBox[0].x.toFloat()/640f * scaleX, stringBox[0].y.toFloat()/640f * scaleY,
                paint
            )
        }

        // Draw bow box (rectangle)
        if (points.bowResults != null && points.bowResults!!.size >= 4) {
            val bowBox = points.bowResults!!
            // Draw four lines connecting the corners
            canvas.drawLine(
                bowBox[0].x.toFloat()/640f * scaleX, bowBox[0].y.toFloat()/640f * scaleY,
                bowBox[1].x.toFloat()/640f * scaleX, bowBox[1].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                bowBox[1].x.toFloat()/640f * scaleX, bowBox[1].y.toFloat()/640f * scaleY,
                bowBox[2].x.toFloat()/640f * scaleX, bowBox[2].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                bowBox[2].x.toFloat()/640f * scaleX, bowBox[2].y.toFloat()/640f * scaleY,
                bowBox[3].x.toFloat()/640f * scaleX, bowBox[3].y.toFloat()/640f * scaleY,
                paint
            )
            canvas.drawLine(
                bowBox[3].x.toFloat()/640f * scaleX, bowBox[3].y.toFloat()/640f * scaleY,
                bowBox[0].x.toFloat()/640f * scaleX, bowBox[0].y.toFloat()/640f * scaleY,
                paint
            )
        }

        // Prepare text paint styles
        val textPaint = Paint().apply {
            color = Color.BLACK
            style = Paint.Style.FILL
            textSize = 56f
            isAntiAlias = true
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }

        // Semi-transparent white rectangle paint
        val labelBackgroundPaint = Paint().apply {
            color = Color.argb(180, 255, 255, 255) // semi-transparent white
            style = Paint.Style.FILL
            isAntiAlias = true
        }

        // Fixed positions from top - below the hand/pose classifications
        val topMargin = 375f  // Below hand (160f) and pose (230f) messages
        val lineSpacing = 60f
        val centerX = bitmap.width / 2f
        val padding = 16f

        var currentY = topMargin

        // Draw classification message if there's an issue
        if (positionMessage.isNotEmpty()) {
            val message = positionMessage
            if (message.isNotEmpty()) {
                val textWidth = textPaint.measureText(message)
                val fm = textPaint.fontMetrics
                val textHeight = fm.bottom - fm.top

                // Rectangle coordinates
                val left = centerX - textWidth / 2 - padding
                val top = currentY + fm.top - padding
                val right = centerX + textWidth / 2 + padding
                val bottom = currentY + fm.bottom + padding

                canvas.drawRect(left, top, right, bottom, labelBackgroundPaint)

                canvas.drawText(message, centerX, currentY, textPaint)
                currentY += (fm.bottom - fm.top) + lineSpacing
            }
        }

        // Draw angle message if there's an issue
        if (angleMessage.isNotEmpty()) {
            val message = angleMessage
            if (message.isNotEmpty()) {
                val textWidth = textPaint.measureText(message)
                val fm = textPaint.fontMetrics
                val textHeight = fm.bottom - fm.top

                // Rectangle coordinates
                val left = centerX - textWidth / 2 - padding
                val top = currentY + fm.top - padding
                val right = centerX + textWidth / 2 + padding
                val bottom = currentY + fm.bottom + padding

                canvas.drawRect(left, top, right, bottom, labelBackgroundPaint)

                canvas.drawText(message, centerX, currentY, textPaint)
            }
        }

        return bitmap
    }

    fun process_frame(bitmap: Bitmap): Bitmap {
        val classificationResult = classify(detect(bitmap))
        val annotatedBitmap = drawPointsOnBitmap(
            bitmap,
            YoloResults(
                bowResults = classificationResult.bow?.toMutableList(),
                stringResults = classificationResult.string?.toMutableList()
            ),
            classificationResult.classification,
            classificationResult.angle
        )
        return annotatedBitmap
        //return new bitmapAndClassifications(annotatedBitmap, classificationResult.classification, classificationResult.angle)
    }

    fun analyzeFrame(bitmap:Bitmap): bitmapAndClassifications {
        val classificationResult = classify(detect(bitmap))
        val annotatedBitmap = drawPointsOnBitmap(
            bitmap,
            YoloResults(
                bowResults = classificationResult.bow?.toMutableList(),
                stringResults = classificationResult.string?.toMutableList()
            ),
            classificationResult.classification,
            classificationResult.angle
        )
        return bitmapAndClassifications(annotatedBitmap, classificationResult.classification, classificationResult.angle)
    }



    private fun Quad.toLegacyPoints(): MutableList<Point> =
        corners.map { Point(it.x * LEGACY_POINT_SCALE, it.y * LEGACY_POINT_SCALE) }.toMutableList()

    fun updatePoints(
        stringBox: MutableList<Point>,
        bowBox: MutableList<Point>
    ) {
        bowPoints = bowBox //change bow points to mutable list
        this.stringPoints = updateStringPoints(stringBox)
    }

    /*
     * Handles updating the queue of string points and the mean string box height (delta)
     * Returns the stringBox with locked top values if outside of threshold
     */
    fun updateStringPoints(stringBox: MutableList<Point>): MutableList<Point> {
        val sortedString = sortStringPoints(stringBox)

        // Height of string box
        val delta_y = kotlin.math.abs(sortedString[0].y - sortedString[3].y)

        deltaQueue.add(delta_y)
        addDelta(delta_y)
        
        // Enforce sliding window
        if (deltaQueue.size > MAX_QUEUE_SIZE) {
            val old = deltaQueue.removeFirst()
            removeDelta(old)
        }

        // First frame: no locking
        if (deltaQueue.size == 1) {
            stringPoints = sortedString
            return sortedString
        }

        val medianDelta = currentMedian()

        // Lock if deviation too large
        if (kotlin.math.abs(medianDelta - delta_y) > MAX_Y_DELTA_THRESHOLD) {
            // Lock top points using median height
            sortedString[0].y = sortedString[3].y - medianDelta
            sortedString[1].y = sortedString[2].y - medianDelta
        }

        // Lock if bow is covering top of string box
        // Need bow box avg top to be above top of string box and within x bounds

        if (bowPoints != null) {
            val sortedBow = sortBowPoints(bowPoints!!.toMutableList())
            val top_avg_bow_y = (sortedBow[0].y + sortedBow[1].y) / 2
            val top_avg_str_y = (sortedString[0].y + sortedString[1].y) / 2
            val bot_avg_bow_y = (sortedBow[2].y + sortedBow[3].y) / 2

            // Top of image is lower y value, bottom is higher

            if ((top_avg_bow_y <= top_avg_str_y) &&
                (bot_avg_bow_y >= (top_avg_str_y - MAX_BOW_DIST_THRESHOLD))) { // bow y-level on string box y-level
                if ((sortedBow[0].x < sortedString[0].x) and (sortedBow[1].x > sortedString[1].x)) { // within x range
                    // Lock top points using median height
                    sortedString[0].y = sortedString[3].y - medianDelta
                    sortedString[1].y = sortedString[2].y - medianDelta
                }
            }
        }

        return sortedString
    }
    //
    fun sortStringPoints(pts: MutableList<Point>): MutableList<Point> {
        // Sort points by y
        val sortedPoints = pts.sortedBy {it.y }

        // Find first 2 and last pts
        val topPoints = sortedPoints.take(2).sortedBy { it.x }      // Sort by X ascending
        val bottomPoints = sortedPoints.drop(2).sortedByDescending { it.x } // Sort by X descending

        return (topPoints + bottomPoints).toMutableList()
    }

    fun sortBowPoints(pts: MutableList<Point>): MutableList<Point> {
        // Sort points by x
        val sortedPoints = pts.sortedBy {it.x}

        // Sort points by y
        val leftPoints = sortedPoints.take(2).sortedBy {it.y} // Sort by Y ascending
        val rightPoints = sortedPoints.drop(2).sortedBy {it.y} // Sort by Y ascending

        return mutableListOf(leftPoints[0], rightPoints[0], rightPoints[1], leftPoints[1])
    }

    fun getMidline(): MutableList<Double> {
        fun distance(pt1: Point, pt2: Point): Double {
            //just distance formula
            return (pt1.x - pt2.x) * (pt1.x - pt2.x) + (pt1.y - pt2.y) * (pt1.y - pt2.y)
        }

        //find length of the sides of the bow rectangle
        val d1 = distance(bowPoints!![0], bowPoints!![1])
        val d2 = distance(bowPoints!![1], bowPoints!![2])
        val d3 = distance(bowPoints!![2], bowPoints!![3])
        val d4 = distance(bowPoints!![3], bowPoints!![0])
        val distances = listOf(d1, d2, d3, d4)

        val minIndex = distances.indexOf(distances.minOrNull()) //find the smallest distance

        //find the two shortest distances to find the end of the bow and set those points as pair1 and pair2
        val (pair1, pair2) = when (minIndex) {
            0 -> Pair(bowPoints!![0] to bowPoints!![1], bowPoints!![2] to bowPoints!![3])
            1 -> Pair(bowPoints!![1] to bowPoints!![2], bowPoints!![3] to bowPoints!![0])
            2 -> Pair(bowPoints!![2] to bowPoints!![3], bowPoints!![0] to bowPoints!![1])
            else -> Pair(bowPoints!![3] to bowPoints!![0], bowPoints!![1] to bowPoints!![2])
        }

        val mid1 = listOf((pair1.first.x + pair1.second.x) / 2, (pair1.first.y + pair1.second.y) / 2)
        val mid2 = listOf((pair2.first.x + pair2.second.x) / 2, (pair2.first.y + pair2.second.y) / 2)

        val dy = mid1[1] - mid2[1]
        val dx = mid1[0] - mid2[0]

        return if (dx == 0.0) {
            mutableListOf(Double.POSITIVE_INFINITY, mid1[0])
        } else {
            val slope = dy / dx
            val intercept = mid1[1] - slope * mid1[0]
            mutableListOf(slope, intercept)
        }
    }

    private fun getVerticalLines(): MutableList<MutableList<Double>> {
        // Extracting corner points
        val topLeft = stringPoints!![0]
        val topRight = stringPoints!![1]
        val botRight = stringPoints!![2]
        val botLeft = stringPoints!![3]
        // Left vertical line (from topLeft to botLeft)

        // Calculate the horizontal distance between the left points
        val dxLeft = topLeft.x - botLeft.x
        // Initialize slope and y-intercept for the left side
        val leftSlope: Double
        val leftYint: Double

        if (dxLeft == 0.0) {
            leftSlope = Double.POSITIVE_INFINITY
            leftYint = -1.0  // Use -1.0 as a flag for undefined intercept
        } else {
            // Calculate slope
            leftSlope = (topLeft.y - botLeft.y) / dxLeft
            // Calculate y-intercept
            leftYint = topLeft.y - leftSlope * topLeft.x
        }

        // Right vertical line (from topRight to botRight)

        val dxRight = topRight.x - botRight.x
        val rightSlope: Double
        val rightYint: Double

        if (dxRight == 0.0) {
            rightSlope = Double.POSITIVE_INFINITY
            rightYint = -1.0
        } else {
            rightSlope = (topRight.y - botRight.y) / dxRight
            rightYint = topRight.y - rightSlope * topRight.x
        }

        // Heights of each side (just the y-coordinates of top and bottom points)
        val leftTopY = topLeft.y
        val leftBotY = botLeft.y
        val rightTopY = topRight.y
        val rightBotY = botRight.y

        // Each line is a MutableList: [slope, intercept, topY, bottomY]
        val leftLine = mutableListOf(leftSlope, leftYint, leftTopY, leftBotY)
        val rightLine = mutableListOf(rightSlope, rightYint, rightTopY, rightBotY)

        // return a list of both lines
        return mutableListOf(leftLine, rightLine)
    }



    private fun intersectsVertical(
        linearLine: MutableList<Double>,
        verticalLines: MutableList<MutableList<Double>>
    ): Int {

        // Midline parameters
        val m = linearLine[0] // slope of the midline
        val b = linearLine[1] // y-intercept of the midline

        // extracts the first vertical line (left side): [slope, yInt, topY, botY]
        val verticalOne = verticalLines[0]
        val verticalTwo = verticalLines[1]

        // Calculates the intersection of the midline with a vertical line
        fun getIntersection(vLine: List<Double>, xRef: Double): Point? {
            val slopeV = vLine[0]
            val interceptV = vLine[1]
            val topY = vLine[2]
            val botY = vLine[3]

            val x: Double
            val y: Double

            if (slopeV == Double.POSITIVE_INFINITY || interceptV == -1.0) {
                x = xRef
                if (m == Double.POSITIVE_INFINITY) return null // both lines vertical
                y = m * x + b
            } else if (m == Double.POSITIVE_INFINITY) {
                // Case: vertical midline
                x = b
                y = slopeV * x + interceptV
            } else if (kotlin.math.abs(m - slopeV) < 1e-6) {
                // parallel lines means no intersection
                return null
            } else {
                x = (interceptV - b) / (m - slopeV)
                y = m * x + b
            }
            // Makes sure intersection y-value is within the vertical segment's range
            val yMin = minOf(topY, botY)
            val yMax = maxOf(topY, botY)

            if (yMin > y || y > yMax) {
                return null
            }


            return Point(x,y)
        }

        // Determine x positions from the bounding box
        val xLeft = stringPoints!![0].x
        val xRight = stringPoints!![1].x

        // Calculate intersections of midline with both vertical string lines
        var pt1 = getIntersection(verticalOne, xLeft)
        var pt2 = getIntersection(verticalTwo, xRight)

        if (pt1 == null || pt2 == null) {
            return 1
        }
//        if (pt1 == null) {
//            pt1 = pt2
//        }
//        if (pt2 == null){
//            pt2 = pt1
//        }
        return bowHeightIntersection(mutableListOf(pt1!!, pt2!!), mutableListOf(verticalOne, verticalTwo))
    }


    /*
     * Determines the height level at which the linear line intersects the vertical lines.

        Returns:
        - 3: Intersection is near top of the box (ht1 or ht2)
        - 2: Intersection is near bottom (hb1 or hb2)
        - 0: Intersection is in middle
     */


    private fun bowHeightIntersection(
        intersectionPoints: MutableList<Point>,
        verticalLines: List<List<Double>>
    ): Int {
        val top_zone_percentage = 0.1
        val bottom_zone_percentage = 0.1

        val vertical_one = verticalLines[0]
        val vertical_two = verticalLines[1]

        val top_y1 = vertical_one[2]
        val top_y2 = vertical_two[2]
        val bot_y1 = vertical_one[3]
        val bot_y2 = vertical_two[3]

        val height = abs(((bot_y1 - top_y1) + (bot_y2 - top_y2)) / 2.0)
        if (height == 0.0) return 0

        val avg_top_y = (top_y1 + top_y2) / 2.0
        val avg_bot_y = (bot_y1 + bot_y2) / 2.0

        val too_high_threshold = avg_top_y + height * top_zone_percentage
        val too_low_threshold = avg_bot_y - height * bottom_zone_percentage

        val intersection_y = intersectionPoints.map { it.y }.average()

        if (intersection_y <= too_high_threshold) {
            return 2
        }

        if (intersection_y >= too_low_threshold) {
            return 3
        }

        return 0
    }

    /*
        Returns median item of a list
     */
    private fun median(values: List<Int>): Double {
        if (values.isEmpty()) throw IllegalArgumentException("Empty list has no median.")

        val sorted = values.sorted()
        val middle = sorted.size / 2

        return if (sorted.size % 2 == 0) {
            (sorted[middle - 1] + sorted[middle]) / 2.0
        } else {
            sorted[middle].toDouble()
        }
    }

    /*
    converts radians to degrees
     */
    private fun degrees(radians: Double): Double {
        return radians * (180.0 / PI)
    }

    /*
    classifies bow angle relative to two vertical lines of string box
     */
    private fun bowAngle(bowLine: MutableList<Double>, verticalLines: MutableList<MutableList<Double>>): Int {
        // grab bow line and vertical lines
        val m_bow: Double = bowLine[0]
        val m1 = verticalLines[0][0]
        val m2 = verticalLines[1][0]  // assuming format: [m1, b1, m2, b2]

        // calculate angles formed for each vertical line's intersection with bow line
        val angle_one: Double = abs(degrees(atan(abs(m_bow - m2) / (1 + m_bow * m2))))
        val angle_two: Double = abs(degrees(atan(abs(m1 - m_bow) / (1 + m1 * m_bow))))

        val min_angle: Double = min(abs(90 - min(angle_one, angle_two)), min(angle_one, angle_two))
        return if (min_angle > maxAngle) {
            BowAngle.TOO_ANGLED.code
        } else {
            BowAngle.GOOD.code
        }  // 1 = Wrong Angle, 0 = Correct Angle
    }

    data class returnBow(
        var heightResult: BowHeight,
        var bow: List<Point>?,
        var string: List<Point>?,
        var angleResult: BowAngle?
    ) {
        constructor(
            classification: Int?,
            bow: List<Point>?,
            string: List<Point>?,
            angle: Int?
        ) : this(
            BowHeight.fromCode(classification),
            bow,
            string,
            angle?.let { BowAngle.fromCode(it) }
        )

        val classification: Int
            get() = heightResult.code

        val angle: Int?
            get() = angleResult?.code
    }

    data class bitmapAndClassifications(
        var bitmap: Bitmap,
        var height: Int?,
        var angle: Int?
    )





    fun classify(results: YoloResults): returnBow {
        val classResults = returnBow(
            heightResult = BowHeight.UNKNOWN,
            bow = null,
            string = null,
            angleResult = null
        )

        if (results.stringResults != null) {
            stringRepeat = 0
            stringPoints = results.stringResults
        } else if (stringRepeat < 5 && stringPoints != null) {
            classResults.heightResult = BowHeight.PARTIAL
            stringRepeat++
            results.stringResults = stringPoints!!.toMutableList()
        } else {
            stringPoints = null
        }

        if (results.bowResults != null) {
            bowRepeat = 0
            bowPoints = results.bowResults
        } else if (bowRepeat < 5 && bowPoints != null) {
            classResults.heightResult = BowHeight.PARTIAL
            bowRepeat++
            results.bowResults = bowPoints!!.toMutableList()
        } else {
            bowPoints = null
        }

        if (stringPoints == null && bowPoints == null) {
            classResults.heightResult = BowHeight.NONE
            return classResults
        }

        if (results.stringResults == null) {
            classResults.heightResult = BowHeight.PARTIAL
            classResults.bow = results.bowResults
            return classResults
        }

        if (results.bowResults == null) {
            classResults.heightResult = BowHeight.PARTIAL
            classResults.string = results.stringResults
            return classResults
        }

        classResults.string = results.stringResults
        classResults.bow = results.bowResults

        updatePoints(results.stringResults!!, results.bowResults!!)

        val midlines = getMidline()
        val vertLines = getVerticalLines()

        val height = BowHeight.fromCode(
            intersectsVertical(midlines, vertLines)
        )

        classResults.heightResult = height

        classResults.angleResult =
            if (height != BowHeight.OUTSIDE &&
                height != BowHeight.PARTIAL) {
                BowAngle.fromCode(bowAngle(midlines, vertLines))
            } else {
                BowAngle.UNKNOWN
            }
        return classResults
    }




    interface DetectorListener {
        fun noDetect()
        fun detected(results: YoloResults, sourceWidth: Int, sourceHeight: Int)
    }

}
