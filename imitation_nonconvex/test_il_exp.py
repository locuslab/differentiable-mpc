"""Run from imitation_nonconvex with python -m unittest test_il_exp."""

import pickle
import tempfile
import unittest
from pathlib import Path

import torch

from il_env import IL_Env
from il_exp import IL_Exp


class TestOptimizerInputs(unittest.TestCase):
    def test_trainable_tensors_are_leaves_on_target_device(self):
        devices = ['cpu']
        if torch.cuda.is_available():
            devices.append('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            devices.append('mps')

        with tempfile.TemporaryDirectory() as work:
            for name in ('pendulum', 'cartpole', 'pendulum-complex'):
                path = Path(work) / (name + '.pkl')
                path.write_bytes(pickle.dumps(IL_Env(name)))
                for device in devices:
                    for mode in ('sysid', 'empc'):
                        with self.subTest(name=name, device=device, mode=mode):
                            exp = IL_Exp(
                                seed=0, device=device, mode=mode, data=str(path),
                                save=str(Path(work) / (name + device + mode)),
                                learn_cost=mode == 'empc', learn_dx=True, n_train=1)
                            params = [exp.env_params]
                            if exp.learn_cost:
                                params.extend([exp.learn_q_logit, exp.learn_p])
                            for param in params:
                                self.assertEqual(param.device.type, device)
                                self.assertTrue(param.requires_grad)
                                self.assertTrue(param.is_leaf)
                            torch.optim.RMSprop(params)
