package expo.modules.camerax

import java.util.Locale

// Pure delegate-selection logic (no Android or TFLite types) so it can be unit tested.
// Detector supplies the real interpreter factories and probe runner.

internal enum class DelegateKind(val label: String) {
    QNN("QNN/HTP"),
    GPU("GPU FP32"),
    CPU("CPU/XNNPACK")
}

/**
 * Checks model outputs from the startup probe. These rules reject every failure mode seen in the
 * Galaxy Note 9 (Mali-G72) A/B tests: all-zero output, NaN/inf output, saturated or constant output,
 * and output that does not change when the input changes.
 */
internal object OutputValidator {

    sealed class Result {
        object Valid : Result() {
            override fun toString() = "valid"
        }
        data class Invalid(val reason: String) : Result() {
            override fun toString() = "invalid ($reason)"
        }
        val isValid: Boolean get() = this is Valid
    }

    // Smallest spread or difference treated as real signal rather than a constant or frozen output.
    const val EPSILON = 1e-6f

    /** Validates one inference: every output tensor must be finite, and the outputs as a whole non-zero and non-constant. */
    fun validateRun(outputs: List<FloatArray>): Result {
        if (outputs.isEmpty() || outputs.all { it.isEmpty() }) return Result.Invalid("no output values")

        var total = 0
        var nonFinite = 0
        var nonZero = 0
        var min = Float.POSITIVE_INFINITY
        var max = Float.NEGATIVE_INFINITY
        for (tensor in outputs) {
            for (v in tensor) {
                total++
                if (!v.isFinite()) {
                    nonFinite++
                    continue
                }
                if (v != 0f) nonZero++
                if (v < min) min = v
                if (v > max) max = v
            }
        }
        if (nonFinite > 0) return Result.Invalid("$nonFinite/$total values are NaN or inf")
        if (nonZero == 0) return Result.Invalid("all $total values are zero")
        if (max - min <= EPSILON) return Result.Invalid("all $total values are constant ($min)")
        return Result.Valid
    }

    /**
     * Validates two inferences on different probe inputs. Each must pass [validateRun], and the
     * outputs must differ, otherwise the delegate is returning frozen results.
     */
    fun validateProbe(first: List<FloatArray>, second: List<FloatArray>): Result {
        validateRun(first).let { if (it is Result.Invalid) return Result.Invalid("probe A: ${it.reason}") }
        validateRun(second).let { if (it is Result.Invalid) return Result.Invalid("probe B: ${it.reason}") }
        if (first.size != second.size || first.indices.any { first[it].size != second[it].size }) {
            return Result.Invalid("probe outputs have different shapes")
        }
        val changed = first.indices.any { t ->
            val a = first[t]
            val b = second[t]
            a.indices.any { abs(a[it] - b[it]) > EPSILON }
        }
        if (!changed) return Result.Invalid("output does not change with input")
        return Result.Valid
    }

    private fun abs(v: Float) = if (v < 0f) -v else v
}

/** Decides whether the Qualcomm QNN/HTP delegate should even be attempted on this device. */
internal object SocDetector {

    // Board/platform codenames used by Snapdragon SoCs (lower case). Prefix matches for msm/sdm/sm.
    private val QUALCOMM_PLATFORM_PREFIXES = listOf("msm", "sdm", "sm", "apq", "qcs", "qcm")
    private val QUALCOMM_PLATFORM_NAMES = setOf(
        "qcom", "kona", "lahaina", "taro", "kalama", "pineapple", "sun", "canoe",
        "lito", "bengal", "holi", "parrot", "crow", "cliffs", "volcano", "trinket",
        "atoll", "sdmmagpie", "msmnile", "yupik", "blair", "monaco", "khaje", "pitti"
    )

    /**
     * @param socManufacturer `Build.SOC_MANUFACTURER` (API 31+), or null on older devices.
     * @param hardware `Build.HARDWARE`
     * @param board `Build.BOARD`
     * @param boardPlatform the `ro.board.platform` system property, or null if unreadable.
     */
    fun isQualcomm(socManufacturer: String?, hardware: String?, board: String?, boardPlatform: String?): Boolean {
        val manufacturer = socManufacturer?.trim()?.lowercase(Locale.ROOT)
        if (!manufacturer.isNullOrEmpty() && manufacturer != "unknown") {
            // API 31+ reports the SoC vendor directly, so trust it over codename heuristics.
            return manufacturer == "qti" || manufacturer.contains("qualcomm")
        }
        return listOf(hardware, board, boardPlatform).any { isQualcommCodename(it) }
    }

    private fun isQualcommCodename(value: String?): Boolean {
        val v = value?.trim()?.lowercase(Locale.ROOT)
        if (v.isNullOrEmpty()) return false
        if (v in QUALCOMM_PLATFORM_NAMES || v.contains("qcom") || v.contains("qualcomm")) return true
        // e.g. msm8998, sdm845, sm8550. Require a digit after the prefix so "smdk..." (Exynos dev boards) or
        // "samsungexynos9810" don't match.
        return QUALCOMM_PLATFORM_PREFIXES.any { p -> v.startsWith(p) && v.length > p.length && v[p.length].isDigit() }
    }
}

/**
 * One interpreter configuration to try. [create] builds it (throwing on failure);
 * [validate] runs the startup probe on it. [release] frees it when rejected.
 */
internal class BackendCandidate<T>(
    val kind: DelegateKind,
    val create: () -> T,
    val validate: (T) -> OutputValidator.Result,
    val release: (T) -> Unit
)

internal data class SelectedBackend<T>(
    val kind: DelegateKind,
    val backend: T,
    val validation: OutputValidator.Result,
    // Why each earlier candidate was rejected, in order, for the startup log line.
    val rejected: List<String>
) {
    fun summary(): String {
        val skipped = if (rejected.isEmpty()) "" else "; rejected: ${rejected.joinToString("; ")}"
        return "Active delegate: ${kind.label}, validation=$validation$skipped"
    }
}

/**
 * Tries candidates in order and returns the first one that is created successfully and whose
 * probe output validates. The last candidate (CPU) is the reference runtime: it is accepted even
 * if its validation fails, because there is nothing safer to fall back to; its result is still
 * reported so a broken model is visible in the log.
 */
internal fun <T> selectBackend(candidates: List<BackendCandidate<T>>): SelectedBackend<T> {
    require(candidates.isNotEmpty()) { "no backend candidates" }
    val rejected = mutableListOf<String>()
    var lastError: Throwable? = null

    candidates.forEachIndexed { index, candidate ->
        val isLast = index == candidates.lastIndex
        val backend = try {
            candidate.create()
        } catch (t: Throwable) {
            lastError = t
            rejected += "${candidate.kind.label} init failed: ${t.message ?: t.javaClass.simpleName}"
            return@forEachIndexed
        }

        val validation = try {
            candidate.validate(backend)
        } catch (t: Throwable) {
            OutputValidator.Result.Invalid("probe threw ${t.javaClass.simpleName}: ${t.message}")
        }

        if (validation.isValid || isLast) {
            return SelectedBackend(candidate.kind, backend, validation, rejected.toList())
        }

        rejected += "${candidate.kind.label} $validation"
        try { candidate.release(backend) } catch (_: Throwable) {}
    }

    throw IllegalStateException("No usable inference backend (${rejected.joinToString("; ")})", lastError)
}

/**
 * Per-frame check for an accelerated delegate after startup. Every invalid frame is dropped;
 * after [maxConsecutiveInvalid] invalid frames in a row the caller should switch to CPU.
 * A valid frame resets the count, so a single glitch does not cost the GPU.
 */
internal class RuntimeOutputGuard(private val maxConsecutiveInvalid: Int = 3) {

    enum class Decision { ACCEPT, DROP, FALLBACK_TO_CPU }

    init {
        require(maxConsecutiveInvalid >= 1) { "maxConsecutiveInvalid must be >= 1" }
    }

    var consecutiveInvalid = 0
        private set
    var lastFailure: OutputValidator.Result.Invalid? = null
        private set

    fun check(outputs: List<FloatArray>): Decision {
        val result = OutputValidator.validateRun(outputs)
        if (result is OutputValidator.Result.Invalid) {
            lastFailure = result
            consecutiveInvalid++
            return if (consecutiveInvalid >= maxConsecutiveInvalid) Decision.FALLBACK_TO_CPU else Decision.DROP
        }
        consecutiveInvalid = 0
        return Decision.ACCEPT
    }
}

/** Parses Linux CPU lists such as "0-7" or "0-3,6" from /sys/devices/system/cpu. */
internal object CpuTopology {

    fun parseCpuList(list: String): Set<Int>? {
        val trimmed = list.trim()
        if (trimmed.isEmpty()) return emptySet()
        val cpus = mutableSetOf<Int>()
        for (part in trimmed.split(',')) {
            val range = part.trim().split('-')
            val start = range[0].toIntOrNull() ?: return null
            val end = if (range.size == 2) range[1].toIntOrNull() ?: return null else start
            if (range.size > 2 || end < start) return null
            for (cpu in start..end) cpus += cpu
        }
        return cpus
    }

    /** True if every possible CPU is online. Unparseable input counts as not all online. */
    fun allPossibleOnline(possible: String, online: String): Boolean {
        val p = parseCpuList(possible) ?: return false
        val o = parseCpuList(online) ?: return false
        return p.isNotEmpty() && o.containsAll(p)
    }
}
