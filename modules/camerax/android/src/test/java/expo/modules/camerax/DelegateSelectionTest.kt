package expo.modules.camerax

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

// Delegate selection and fallback (task 3P). Failure modes come from the Galaxy Note 9
// A/B tests: all-zero, NaN, saturated/inf and frozen GPU output.

class DelegateSelectionTest {

    // ---- fixtures ----

    // Roughly YOLO-OBB shaped: varied geometry plus small scores.
    private fun validOutput(seed: Int = 0) = listOf(FloatArray(64) { i -> ((i * 31 + seed * 17) % 640).toFloat() + 0.01f * (i % 7) })
    private fun zeros() = listOf(FloatArray(64))
    private fun nans() = listOf(FloatArray(64) { Float.NaN })
    private fun saturatedWithInf() = listOf(FloatArray(64) { i -> if (i % 4 == 0) Float.POSITIVE_INFINITY else 1f })
    private fun constant(v: Float) = listOf(FloatArray(64) { v })

    private val valid = OutputValidator.Result.Valid
    private fun invalid(reason: String = "bad") = OutputValidator.Result.Invalid(reason)

    /** Fake backend that records whether it was released. */
    private class Fake(val name: String) { var released = false }

    private fun candidate(
        kind: DelegateKind,
        fake: Fake = Fake(kind.name),
        createThrows: Throwable? = null,
        result: OutputValidator.Result = OutputValidator.Result.Valid,
        validateThrows: Throwable? = null,
        createdLog: MutableList<DelegateKind>? = null
    ) = BackendCandidate(
        kind,
        create = {
            createdLog?.add(kind)
            createThrows?.let { throw it }
            fake
        },
        validate = { validateThrows?.let { throw it }; result },
        release = { it.released = true }
    )

    // ---- OutputValidator.validateRun ----

    @Test
    fun validateRun_acceptsFiniteVariedOutput() {
        assertTrue(OutputValidator.validateRun(validOutput()).isValid)
    }

    @Test
    fun validateRun_rejectsAllZero() {
        val r = OutputValidator.validateRun(zeros())
        assertTrue(r is OutputValidator.Result.Invalid && r.reason.contains("zero"))
    }

    @Test
    fun validateRun_rejectsNaN() {
        val r = OutputValidator.validateRun(nans())
        assertTrue(r is OutputValidator.Result.Invalid && r.reason.contains("NaN"))
    }

    @Test
    fun validateRun_rejectsSingleNaNAmongValidValues() {
        val out = validOutput().map { it.copyOf() }
        out[0][10] = Float.NaN
        assertFalse(OutputValidator.validateRun(out).isValid)
    }

    @Test
    fun validateRun_rejectsSaturatedOutputWithInfGeometry() {
        assertFalse(OutputValidator.validateRun(saturatedWithInf()).isValid)
    }

    @Test
    fun validateRun_rejectsConstantNonZero() {
        val r = OutputValidator.validateRun(constant(1f))
        assertTrue(r is OutputValidator.Result.Invalid && r.reason.contains("constant"))
    }

    @Test
    fun validateRun_rejectsEmpty() {
        assertFalse(OutputValidator.validateRun(emptyList()).isValid)
        assertFalse(OutputValidator.validateRun(listOf(FloatArray(0))).isValid)
    }

    @Test
    fun validateRun_checksAcrossAllOutputTensors() {
        // Multi-output model: one tensor zero, another varied → overall valid; any NaN → invalid.
        assertTrue(OutputValidator.validateRun(zeros() + validOutput()).isValid)
        assertFalse(OutputValidator.validateRun(validOutput() + nans()).isValid)
    }

    @Test
    fun validateRun_acceptsTinyButNonZeroScores() {
        // CPU/FP32 GPU on the placeholder model produce valid but very small scores.
        val out = listOf(FloatArray(64) { i -> if (i < 32) i * 10f else 1e-4f * (i - 32) })
        assertTrue(OutputValidator.validateRun(out).isValid)
    }

    // ---- OutputValidator.validateProbe ----

    @Test
    fun validateProbe_acceptsOutputThatChangesWithInput() {
        assertTrue(OutputValidator.validateProbe(validOutput(1), validOutput(2)).isValid)
    }

    @Test
    fun validateProbe_rejectsFrozenOutput() {
        // Production GPU returned byte-identical output for different inputs.
        val frozen = validOutput(3)
        val r = OutputValidator.validateProbe(frozen, frozen.map { it.copyOf() })
        assertTrue(r is OutputValidator.Result.Invalid && r.reason.contains("does not change"))
    }

    @Test
    fun validateProbe_rejectsIfEitherRunInvalid() {
        assertFalse(OutputValidator.validateProbe(zeros(), validOutput()).isValid)
        assertFalse(OutputValidator.validateProbe(validOutput(), nans()).isValid)
    }

    @Test
    fun validateProbe_rejectsMismatchedShapes() {
        assertFalse(OutputValidator.validateProbe(validOutput(), listOf(FloatArray(32) { it.toFloat() })).isValid)
    }

    // ---- selectBackend ----

    @Test
    fun select_prefersFirstValidCandidate() {
        val qnn = Fake("qnn")
        val s = selectBackend(listOf(
            candidate(DelegateKind.QNN, qnn),
            candidate(DelegateKind.GPU),
            candidate(DelegateKind.CPU)
        ))
        assertEquals(DelegateKind.QNN, s.kind)
        assertSame(qnn, s.backend)
        assertTrue(s.rejected.isEmpty())
        assertFalse(qnn.released)
    }

    @Test
    fun select_gpuInvalidOutput_fallsBackToCpu_andReleasesGpu() {
        val gpu = Fake("gpu")
        val cpu = Fake("cpu")
        val s = selectBackend(listOf(
            candidate(DelegateKind.GPU, gpu, result = invalid("all 58800 values are zero")),
            candidate(DelegateKind.CPU, cpu)
        ))
        assertEquals(DelegateKind.CPU, s.kind)
        assertSame(cpu, s.backend)
        assertTrue(gpu.released)
        assertFalse(cpu.released)
        assertEquals(1, s.rejected.size)
        assertTrue(s.rejected[0].contains("GPU") && s.rejected[0].contains("zero"))
        assertTrue(s.summary().contains("CPU/XNNPACK"))
    }

    @Test
    fun select_gpuInitThrows_fallsBackToCpu() {
        val s = selectBackend(listOf(
            candidate(DelegateKind.GPU, createThrows = IllegalArgumentException("No shader implementation for transpose")),
            candidate(DelegateKind.CPU)
        ))
        assertEquals(DelegateKind.CPU, s.kind)
        assertTrue(s.rejected[0].contains("init failed") && s.rejected[0].contains("transpose"))
    }

    @Test
    fun select_probeThrows_isTreatedAsInvalid() {
        val gpu = Fake("gpu")
        val s = selectBackend(listOf(
            candidate(DelegateKind.GPU, gpu, validateThrows = IllegalStateException("boom")),
            candidate(DelegateKind.CPU)
        ))
        assertEquals(DelegateKind.CPU, s.kind)
        assertTrue(gpu.released)
    }

    @Test
    fun select_qnnFails_thenGpuValid_usesGpu() {
        val qnn = Fake("qnn")
        val created = mutableListOf<DelegateKind>()
        val s = selectBackend(listOf(
            candidate(DelegateKind.QNN, qnn, result = invalid(), createdLog = created),
            candidate(DelegateKind.GPU, createdLog = created),
            candidate(DelegateKind.CPU, createdLog = created)
        ))
        assertEquals(DelegateKind.GPU, s.kind)
        assertTrue(qnn.released)
        // CPU is not even built when GPU validates.
        assertEquals(listOf(DelegateKind.QNN, DelegateKind.GPU), created)
    }

    @Test
    fun select_lastCandidateAcceptedEvenIfValidationFails() {
        val cpu = Fake("cpu")
        val s = selectBackend(listOf(candidate(DelegateKind.CPU, cpu, result = invalid("model broken"))))
        assertSame(cpu, s.backend)
        assertFalse(s.validation.isValid)
        assertFalse(cpu.released)
    }

    @Test
    fun select_allCreationsFail_throws() {
        try {
            selectBackend(listOf(
                candidate(DelegateKind.GPU, createThrows = RuntimeException("gpu")),
                candidate(DelegateKind.CPU, createThrows = RuntimeException("cpu"))
            ))
            fail("expected IllegalStateException")
        } catch (e: IllegalStateException) {
            assertTrue(e.message!!.contains("gpu") && e.message!!.contains("cpu"))
        }
    }

    // ---- SocDetector (QNN gating) ----

    @Test
    fun soc_galaxyNote9Exynos_isNotQualcomm() {
        // SM-N960F, Android 10: no SOC_MANUFACTURER.
        assertFalse(SocDetector.isQualcomm(null, "samsungexynos9810", "universal9810", "exynos5"))
    }

    @Test
    fun soc_qualcommViaSocManufacturer() {
        assertTrue(SocDetector.isQualcomm("QTI", "qcom", "kalama", "kalama"))
        assertTrue(SocDetector.isQualcomm("Qualcomm", null, null, null))
    }

    @Test
    fun soc_nonQualcommSocManufacturer_winsOverCodenames() {
        assertFalse(SocDetector.isQualcomm("Samsung", "s5e9925", "s5e9925", "s5e9925"))
        assertFalse(SocDetector.isQualcomm("Mediatek", "mt6893", "mt6893", "mt6893"))
        assertFalse(SocDetector.isQualcomm("Google", "tensor", "oriole", "gs101"))
    }

    @Test
    fun soc_unknownSocManufacturer_usesCodenames() {
        assertTrue(SocDetector.isQualcomm("unknown", "qcom", "msmnile", "msmnile"))
    }

    @Test
    fun soc_preApi31Qualcomm_detectedFromHardwareBoardOrPlatform() {
        assertTrue(SocDetector.isQualcomm(null, "qcom", "sdm845", "sdm845"))
        assertTrue(SocDetector.isQualcomm(null, "unknownhw", "unknownboard", "kona"))
        assertTrue(SocDetector.isQualcomm(null, null, "msm8998", null))
        assertTrue(SocDetector.isQualcomm(null, null, null, "sm6150"))
    }

    @Test
    fun soc_preApi31NonQualcomm_notDetected() {
        assertFalse(SocDetector.isQualcomm(null, "mt6765", "k65v1_64", "mt6765"))
        assertFalse(SocDetector.isQualcomm(null, "smdk4x12", "smdk4x12", "exynos4"))
        assertFalse(SocDetector.isQualcomm(null, null, null, null))
        assertFalse(SocDetector.isQualcomm("", "", "", ""))
    }

    // ---- RuntimeOutputGuard ----

    @Test
    fun guard_acceptsValidFrames() {
        val g = RuntimeOutputGuard(3)
        repeat(10) { assertEquals(RuntimeOutputGuard.Decision.ACCEPT, g.check(validOutput(it))) }
        assertEquals(0, g.consecutiveInvalid)
    }

    @Test
    fun guard_dropsInvalidFrames_thenFallsBackAfterThreshold() {
        val g = RuntimeOutputGuard(3)
        assertEquals(RuntimeOutputGuard.Decision.DROP, g.check(zeros()))
        assertEquals(RuntimeOutputGuard.Decision.DROP, g.check(nans()))
        assertEquals(RuntimeOutputGuard.Decision.FALLBACK_TO_CPU, g.check(saturatedWithInf()))
        assertTrue(g.lastFailure!!.reason.contains("NaN or inf"))
    }

    @Test
    fun guard_validFrameResetsCount() {
        val g = RuntimeOutputGuard(3)
        g.check(zeros())
        g.check(zeros())
        assertEquals(RuntimeOutputGuard.Decision.ACCEPT, g.check(validOutput()))
        assertEquals(RuntimeOutputGuard.Decision.DROP, g.check(zeros()))
        assertEquals(RuntimeOutputGuard.Decision.DROP, g.check(zeros()))
        assertEquals(RuntimeOutputGuard.Decision.FALLBACK_TO_CPU, g.check(zeros()))
    }

    // ---- CpuTopology (CPU priming before GPU init) ----

    @Test
    fun cpuList_parsesRangesAndSingles() {
        assertEquals((0..7).toSet(), CpuTopology.parseCpuList("0-7\n"))
        assertEquals(setOf(0, 1, 2, 3, 6), CpuTopology.parseCpuList("0-3,6"))
        assertEquals(emptySet<Int>(), CpuTopology.parseCpuList(""))
        assertEquals(null, CpuTopology.parseCpuList("0-x"))
        assertEquals(null, CpuTopology.parseCpuList("5-2"))
    }

    @Test
    fun cpuList_allOnline_onlyWhenEveryPossibleCpuIsOnline() {
        assertTrue(CpuTopology.allPossibleOnline("0-7", "0-7"))
        // Exynos 9810 states seen while the GPU kernels compile.
        assertFalse(CpuTopology.allPossibleOnline("0-7", "0-5"))
        assertFalse(CpuTopology.allPossibleOnline("0-7", "0-4"))
        assertFalse(CpuTopology.allPossibleOnline("0-7", "0-3,5-7"))
        assertFalse(CpuTopology.allPossibleOnline("", "0-7"))
        assertFalse(CpuTopology.allPossibleOnline("0-7", "garbage"))
    }
}
