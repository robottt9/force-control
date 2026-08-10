import unittest
from pathlib import Path

import numpy as np

from rebot_force_control.simulation import SimulationConfig, run_simulation


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "rebot_b601_force.xml"


class SimulationTest(unittest.TestCase):
    def test_invalid_phase_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "phase times"):
            SimulationConfig(hold_duration=3.0, approach_end=2.0).validate()

    def test_force_ramp_must_fit_before_second_target(self):
        with self.assertRaisesRegex(ValueError, "force ramp"):
            SimulationConfig(force_ramp_duration=3.0).validate()

    def test_short_contact_run_remains_finite(self):
        config = SimulationConfig(
            duration=1.6,
            hold_duration=0.15,
            approach_end=0.55,
            contact_start_time=0.75,
            force_step_time=1.2,
            force_ramp_duration=0.25,
            first_force=3.0,
            second_force=4.0,
        )
        collision_pairs = set()

        def capture_contacts(model, data):
            for index in range(data.ncon):
                contact = data.contact[index]
                names = frozenset(
                    {
                        model.geom(int(contact.geom1)).name,
                        model.geom(int(contact.geom2)).name,
                    }
                )
                collision_pairs.add(names)

        result = run_simulation(
            MODEL_PATH,
            simulation_config=config,
            step_callback=capture_contacts,
        )
        force = result.samples[:, result.columns.index("force_measured_n")]

        self.assertTrue(np.all(np.isfinite(result.samples)))
        self.assertGreater(float(np.max(force)), 2.0)
        self.assertEqual(result.samples.shape[0], 1601)
        self.assertEqual(
            collision_pairs,
            {frozenset({"ee_collision", "contact_wall"})},
        )


if __name__ == "__main__":
    unittest.main()
