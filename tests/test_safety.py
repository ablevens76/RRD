"""Unit tests for exact acoustic SPL, summing, propagation, NIOSH/OSHA dose, and interlocks."""

from __future__ import annotations

import math
import unittest
import xml.etree.ElementTree as ET

from pattern_projector.safety import (
    P_REF_PA,
    assess_exposure,
    compute_noise_dose,
    duty_cycle_leq,
    estimate_array_pressure_pa,
    inverse_square_attenuation,
    niosh_allowed_hours,
    osha_allowed_hours,
    pressure_from_spl,
    render_exposure_svg,
    spl_from_pressure,
    sum_phasors_spl,
    sum_spl_coherent,
    sum_spl_incoherent,
    vpp_to_vrms,
)


class TestAcousticMath(unittest.TestCase):
    def test_spl_exact_reference_points(self) -> None:
        self.assertAlmostEqual(spl_from_pressure(P_REF_PA), 0.0, places=12)
        self.assertAlmostEqual(spl_from_pressure(1.0), 20.0 * math.log10(1.0 / 20e-6), places=12)
        self.assertAlmostEqual(spl_from_pressure(1.0), 93.9794000867, places=6)
        self.assertEqual(spl_from_pressure(0.0), -math.inf)
        self.assertAlmostEqual(pressure_from_spl(94.0), 20e-6 * 10 ** (94.0 / 20.0), places=12)
        self.assertAlmostEqual(pressure_from_spl(spl_from_pressure(0.37)), 0.37, places=12)

    def test_vpp_to_vrms_sine_default(self) -> None:
        self.assertAlmostEqual(vpp_to_vrms(2.0 * math.sqrt(2.0)), 1.0, places=12)
        self.assertAlmostEqual(vpp_to_vrms(20.0), 20.0 / (2.0 * math.sqrt(2.0)), places=12)

    def test_coherent_vs_incoherent_doubling(self) -> None:
        incoh = sum_spl_incoherent([80.0, 80.0])
        coh = sum_spl_coherent([80.0, 80.0])
        self.assertAlmostEqual(incoh - 80.0, 10.0 * math.log10(2.0), places=10)
        self.assertAlmostEqual(coh - 80.0, 20.0 * math.log10(2.0), places=10)
        # 16 equal sources: +12.04 dB incoherent, +24.08 dB coherent
        self.assertAlmostEqual(sum_spl_incoherent([70.0] * 16), 70.0 + 10.0 * math.log10(16), places=10)
        self.assertAlmostEqual(sum_spl_coherent([70.0] * 16), 70.0 + 20.0 * math.log10(16), places=10)

    def test_phasor_interference(self) -> None:
        # Constructive (0 rad) matches coherent sum; destructive (pi rad) cancels to -inf.
        p = 0.5
        self.assertAlmostEqual(sum_phasors_spl([p, p], [0.0, 0.0]), spl_from_pressure(1.0), places=10)
        self.assertEqual(sum_phasors_spl([p, p], [0.0, math.pi]), -math.inf)

    def test_inverse_square_and_duty_cycle(self) -> None:
        self.assertAlmostEqual(inverse_square_attenuation(100.0, 2.0, ref_distance_m=1.0), 100.0 - 20.0 * math.log10(2.0), places=10)
        self.assertAlmostEqual(inverse_square_attenuation(100.0, 10.0, ref_distance_m=1.0), 80.0, places=10)
        self.assertAlmostEqual(inverse_square_attenuation(100.0, 3.0, ref_distance_m=1.0, air_absorption_db_per_m=1.5), 100.0 - 20.0 * math.log10(3.0) - 3.0, places=10)
        self.assertAlmostEqual(duty_cycle_leq(90.0, 0.5), 90.0 - 10.0 * math.log10(2.0), places=10)
        self.assertAlmostEqual(duty_cycle_leq(90.0, 0.1), 80.0, places=10)

    def test_array_pressure_gain_modes(self) -> None:
        p_coh = estimate_array_pressure_pa(16, 20.0, 1.0, sensitivity_pa_per_vrms_at_1m=0.01, coherent=True)
        p_inc = estimate_array_pressure_pa(16, 20.0, 1.0, sensitivity_pa_per_vrms_at_1m=0.01, coherent=False)
        self.assertAlmostEqual(p_coh / p_inc, math.sqrt(16.0), places=12)
        p_2m = estimate_array_pressure_pa(16, 20.0, 2.0, sensitivity_pa_per_vrms_at_1m=0.01, coherent=True)
        self.assertAlmostEqual(p_coh / p_2m, 2.0, places=12)


class TestRegulatoryLimits(unittest.TestCase):
    def test_niosh_85_dba_3db_exchange(self) -> None:
        self.assertAlmostEqual(niosh_allowed_hours(85.0), 8.0, places=12)
        self.assertAlmostEqual(niosh_allowed_hours(88.0), 4.0, places=12)
        self.assertAlmostEqual(niosh_allowed_hours(91.0), 2.0, places=12)
        self.assertAlmostEqual(niosh_allowed_hours(94.0), 1.0, places=12)
        self.assertAlmostEqual(niosh_allowed_hours(97.0), 0.5, places=12)
        self.assertAlmostEqual(niosh_allowed_hours(100.0), 0.25, places=12)

    def test_osha_90_dba_5db_exchange_and_threshold(self) -> None:
        self.assertAlmostEqual(osha_allowed_hours(90.0), 8.0, places=12)
        self.assertAlmostEqual(osha_allowed_hours(95.0), 4.0, places=12)
        self.assertAlmostEqual(osha_allowed_hours(100.0), 2.0, places=12)
        self.assertAlmostEqual(osha_allowed_hours(105.0), 1.0, places=12)
        self.assertAlmostEqual(osha_allowed_hours(110.0), 0.5, places=12)
        self.assertAlmostEqual(osha_allowed_hours(115.0), 0.25, places=12)
        # Below 80 dBA OSHA HCP integration threshold -> infinite allowed time
        self.assertEqual(osha_allowed_hours(79.9), math.inf)
        self.assertTrue(math.isfinite(osha_allowed_hours(79.9, threshold_db=None)))

    def test_multi_event_dose_and_twa(self) -> None:
        # 4h @ 88 dBA (100% NIOSH) + 4h @ 85 dBA (50% NIOSH) = 150% dose
        dose, twa = compute_noise_dose([(88.0, 4.0), (85.0, 4.0)], criterion_db=85.0, exchange_db=3.0)
        self.assertAlmostEqual(dose, 150.0, places=10)
        self.assertAlmostEqual(twa, 85.0 + (3.0 / math.log10(2.0)) * math.log10(1.5), places=10)

        # 4h @ 95 dBA (100% OSHA) -> 100% dose, 90 dBA TWA
        odose, otwa = compute_noise_dose([(95.0, 4.0)], criterion_db=90.0, exchange_db=5.0, threshold_db=80.0)
        self.assertAlmostEqual(odose, 100.0, places=10)
        self.assertAlmostEqual(otwa, 90.0, places=10)

        # Famous regulatory milestone: 8h @ 85 dBA -> 100% NIOSH REL, 50% OSHA HCP Action Level, 0% OSHA PEL (90 dBA gate)
        niosh_85, _ = compute_noise_dose([(85.0, 8.0)], criterion_db=85.0, exchange_db=3.0)
        osha_hcp_85, _ = compute_noise_dose([(85.0, 8.0)], criterion_db=90.0, exchange_db=5.0, threshold_db=80.0)
        osha_pel_85, _ = compute_noise_dose([(85.0, 8.0)], criterion_db=90.0, exchange_db=5.0, threshold_db=90.0)
        self.assertAlmostEqual(niosh_85, 100.0, places=10)
        self.assertAlmostEqual(osha_hcp_85, 50.0, places=10)
        self.assertEqual(osha_pel_85, 0.0)

    def test_interlock_escalation_and_duty_warning(self) -> None:
        quiet = assess_exposure(n_elements=1, vpp=0.1, distance_m=2.0, sensitivity_pa_per_vrms_at_1m=0.01)
        self.assertEqual(quiet.interlock_level, "OK")

        loud = assess_exposure(n_elements=32, vpp=40.0, distance_m=0.1, sensitivity_pa_per_vrms_at_1m=0.05, coherent=True, duty_cycle=1.0)
        self.assertEqual(loud.interlock_level, "LOCKOUT")
        self.assertTrue(any("HARD INTERLOCK" in w for w in loud.warnings))

        # Pulsed low-duty high on-level still emits peak/on-level caution note
        pulsed = assess_exposure(n_elements=16, vpp=20.0, distance_m=0.2, sensitivity_pa_per_vrms_at_1m=0.05, coherent=True, duty_cycle=0.05)
        self.assertTrue(any("Duty cycling" in w or "LOCKOUT" in w for w in pulsed.warnings))

    def test_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            spl_from_pressure(-0.1)
        with self.assertRaises(ValueError):
            spl_from_pressure(float("nan"))
        with self.assertRaises(ValueError):
            duty_cycle_leq(90.0, 0.0)
        with self.assertRaises(ValueError):
            duty_cycle_leq(90.0, 1.5)
        with self.assertRaises(ValueError):
            inverse_square_attenuation(90.0, 0.0)

    def test_exposure_svg_is_valid_xml(self) -> None:
        svg = render_exposure_svg(102.5, active_duty=0.25, title='SPL <test>')
        self.assertNotIn("<test>", svg)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
