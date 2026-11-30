"""Preset checks and real small training/checkpoint/resume regression tests.

The configuration tests need no PyTorch. Numerical training tests explicitly
skip when PyTorch is absent; they use the real generated dataset and tiny CNN,
never download an image backbone and never claim smoke output has useful quality.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from heightmap_image.config import FAMILIES, PROFILES, config_fingerprint, experiment_config, load_config, save_config, validate_config

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    TORCH_AVAILABLE = False
else:
    TORCH_AVAILABLE = True
    from torch.utils.data import DataLoader
    from heightmap_image.data import ImageTerrainDataset
    from heightmap_image.diffusion import DiffusionSchedule
    from heightmap_image.models import build_system
    from heightmap_image.synthetic import generate_dataset
    from heightmap_image.training import _loss, _style_consistency, load_checkpoint, train_experiment


class ImageConfigurationTests(unittest.TestCase):
    def test_all_twelve_presets_obey_encoder_and_target_geometry_contracts(self):
        for profile in PROFILES:
            for family in FAMILIES:
                with self.subTest(profile=profile, family=family):
                    c = experiment_config(family, profile)
                    self.assertEqual(validate_config(c), c)
                    self.assertEqual(c["training"]["style_consistency_weight"], 0.)
                    if profile != "smoke":
                        self.assertEqual(c["data"]["image_size"] % 14, 0)
                        self.assertTrue(c["encoder"]["freeze"])
                        self.assertFalse(c["encoder"]["allow_download"])
                    if family in ("ldm", "dit"):
                        self.assertEqual(c["data"]["height_size"] % 4, 0)

    def test_noninteger_loop_and_loader_sizes_are_rejected_early(self):
        for section, key in (("training", "epochs"), ("training", "batch_size"), ("data", "height_size")):
            with self.subTest(section=section, key=key):
                c = experiment_config()
                c[section][key] = float(c[section][key])
                with self.assertRaises(ValueError):
                    validate_config(c)

    def test_invalid_encoder_and_attention_geometry_are_rejected_without_torch(self):
        mutations = [
            ("encoder", "token_dim", 34), ("encoder", "token_grid", 33),
            ("model", "base_channels", 10), ("model", "attention_heads", 3),
            ("model", "hidden_size", 33), ("model", "attention_levels", [9]),
        ]
        for section, key, value in mutations:
            with self.subTest(section=section, key=key):
                c = experiment_config()
                c[section][key] = value
                with self.assertRaises(ValueError):
                    validate_config(c)
        c = experiment_config(profile="pilot")
        c["data"]["image_size"] = 225
        with self.assertRaises(ValueError):
            validate_config(c)
        c = experiment_config(profile="pilot")
        c["encoder"]["repo"] = "facebookresearch/dinov2:main"
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_style_consistency_weight_and_boolean_permissions_are_validated(self):
        c = experiment_config()
        c["training"]["style_consistency_weight"] = .05
        self.assertEqual(validate_config(c)["training"]["style_consistency_weight"], .05)
        for value in (-1, float("nan"), True):
            c["training"]["style_consistency_weight"] = value
            with self.assertRaises(ValueError):
                validate_config(c)
        c = experiment_config()
        c["encoder"]["allow_download"] = "false"
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_resume_fingerprint_ignores_relocation_but_detects_semantic_changes(self):
        c = experiment_config()
        moved = copy.deepcopy(c)
        moved["data"]["root"] = "/another/dataset"
        moved["output_dir"] = "/another/run"
        moved["encoder"]["local_repo"] = "/another/pinned/source"
        moved["encoder"]["weights_path"] = "/another/cached/weights.pth"
        moved["encoder"]["allow_download"] = True
        moved["training"]["device"] = "cpu"
        self.assertEqual(config_fingerprint(c), config_fingerprint(moved))
        moved["training"]["style_consistency_weight"] = .05
        self.assertNotEqual(config_fingerprint(c), config_fingerprint(moved))

    def test_saved_yaml_is_a_round_trip_without_model_imports(self):
        c = experiment_config("dit", "full")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"experiment.yaml"
            save_config(c, path)
            self.assertEqual(load_config(path), c)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable: real training, checkpoint and resume checks not executed")
class ImageTrainingTests(unittest.TestCase):
    def test_style_loss_is_invariant_to_uneven_microbatches_and_eligible_fraction(self):
        first = torch.tensor([1., 3., 2., 5., 4.]).reshape(5, 1, 1, 1).requires_grad_()
        second = torch.zeros_like(first)
        eligible = torch.tensor([True, False, True, True, False])
        combined = _style_consistency(first, second, eligible)
        accumulated = (_style_consistency(first[:2], second[:2], eligible[:2]) * 2
                       + _style_consistency(first[2:], second[2:], eligible[2:]) * 3) / 5
        torch.testing.assert_close(combined, torch.tensor(6.))
        torch.testing.assert_close(combined, accumulated)
        gradient_full, = torch.autograd.grad(combined, first, retain_graph=True)
        gradient_parts, = torch.autograd.grad(accumulated, first)
        torch.testing.assert_close(gradient_full, gradient_parts)

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.data = Path(cls.temporary.name)/"data"
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        generate_dataset(cls.data, terrain_count=6, height_size=32, image_size=32, views=1,
                         styles=("natural", "clay"), seed=83, extent_m=128.)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)
        cls.temporary.cleanup()

    def config(self, family, directory, epochs=1):
        c = experiment_config(family, "smoke", dataset_dir=self.data, output_dir=directory, seed=17)
        c["training"].update(device="cpu", amp=False, epochs=epochs, limit_train_batches=2, limit_val_batches=1)
        return c

    def test_all_four_families_train_reload_and_completed_resume_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            for family in FAMILIES:
                with self.subTest(family=family):
                    c = self.config(family, Path(temporary)/family)
                    report = train_experiment(c)
                    self.assertTrue(report["completed"])
                    state = load_checkpoint(report["best_checkpoint"])
                    self.assertEqual(state["phase"], "train")
                    self.assertGreater(state["global_step"], 0)
                    if family in ("ldm", "dit"):
                        self.assertGreater(state["latent_scale"], 0.)
                    reloaded = build_system(c, initialize_pretrained=False).eval()
                    reloaded.load_state_dict(state["model"], strict=True)
                    parameters = dict(reloaded.named_parameters())
                    with torch.no_grad():
                        for name, value in state["ema"].items():
                            parameters[name].copy_(value)
                        condition = reloaded.encode_condition(torch.rand(1, 3, 64, 64), 128.)
                        if family == "unet":
                            prediction = reloaded.regress(condition, 32)
                        else:
                            x = torch.zeros(reloaded.noise_shape(1, 32))
                            prediction = reloaded.predict(x, torch.tensor([0]), condition)
                    self.assertTrue(torch.isfinite(prediction).all().item())
                    last_path = Path(report["last_checkpoint"])
                    before = last_path.stat().st_mtime_ns
                    again = train_experiment(c, resume=True)
                    self.assertEqual(again["global_step"], report["global_step"])
                    self.assertEqual(last_path.stat().st_mtime_ns, before)

    def test_interrupted_epoch_resume_matches_uninterrupted_weights_in_all_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            for family in FAMILIES:
                with self.subTest(family=family):
                    full = self.config(family, Path(temporary)/f"{family}_full", epochs=2)
                    partial = self.config(family, Path(temporary)/f"{family}_resume", epochs=2)
                    full_result = train_experiment(full)
                    first_result = train_experiment(partial, stop_after_epochs=1)
                    self.assertFalse(first_result["completed"])
                    resumed_result = train_experiment(partial, resume=True)
                    expected = load_checkpoint(full_result["last_checkpoint"])
                    actual = load_checkpoint(resumed_result["last_checkpoint"])
                    self.assertEqual(actual["global_step"], expected["global_step"])
                    self.assertEqual(actual["latent_scale"], expected["latent_scale"])
                    for name in expected["model"]:
                        torch.testing.assert_close(actual["model"][name], expected["model"][name], atol=0., rtol=0.)
                    for name in expected["ema"]:
                        torch.testing.assert_close(actual["ema"][name], expected["ema"][name], atol=0., rtol=0.)

    def test_resume_rejects_changed_dataset_generation_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary)/"copied_data"
            shutil.copytree(self.data, copied)
            c = self.config("unet", Path(temporary)/"run")
            c["data"]["root"] = str(copied)
            train_experiment(c)
            metadata_path = copied/"dataset.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.setdefault("generation_config", {})["seed"] = 999_999
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_experiment(c, resume=True)

    def test_early_stopped_vae_does_not_restart_when_resuming_phase_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            c = self.config("ldm", Path(temporary)/"run")
            c["vae"]["epochs"] = 4
            c["training"]["early_stopping_patience"] = 1
            original_loss = _loss
            def plateau(*args, **kwargs):
                loss = original_loss(*args, **kwargs)
                phase, training = args[6:8]
                return loss*0.+1. if phase == "vae" and not training else loss
            with patch("heightmap_image.training._loss", side_effect=plateau):
                paused = train_experiment(c, stop_after_epochs=2)
                self.assertEqual(paused["phase"], "vae")
                checkpoint = load_checkpoint(paused["last_checkpoint"])
                self.assertTrue(checkpoint["phase_done"])
                self.assertEqual(checkpoint["epoch"], 2)
                result = train_experiment(c, resume=True)
            history = load_checkpoint(result["last_checkpoint"])["history"]
            self.assertEqual(sum(row["phase"] == "vae" for row in history), 2)
            self.assertTrue(result["completed"])

    def test_validation_noise_is_independent_of_global_training_rng(self):
        c = self.config("ddpm", "unused")
        dataset = ImageTerrainDataset(self.data, "val", image_size=64)
        batch = next(iter(DataLoader(dataset, batch_size=2)))
        system = build_system(c).eval()
        schedule = DiffusionSchedule(c["diffusion"]["timesteps"])
        with patch.object(system, "predict", wraps=system.predict) as predict:
            first = _loss(system, schedule, batch, c, dataset.normalization, torch.device("cpu"),
                          "train", False, 1., torch.Generator().manual_seed(70))
            first_x, first_t = predict.call_args.args[:2]
            torch.randn(1000)
            second = _loss(system, schedule, batch, c, dataset.normalization, torch.device("cpu"),
                           "train", False, 1., torch.Generator().manual_seed(70))
            second_x, second_t = predict.call_args.args[:2]
        torch.testing.assert_close(first_x, second_x, atol=0., rtol=0.)
        torch.testing.assert_close(first_t, second_t)
        torch.testing.assert_close(first, second, atol=0., rtol=0.)

    def test_uneven_microbatch_accumulation_matches_one_macro_batch(self):
        real_dataset = ImageTerrainDataset
        class ThreeSamples:
            def __init__(self, *args, **kwargs):
                self.base = real_dataset(*args, **kwargs)
                self.shape, self.normalization = self.base.shape, self.base.normalization
                self.count = min(3, len(self.base))
            def __len__(self):
                return self.count
            def __getitem__(self, index):
                return self.base[index]
            def set_epoch(self, epoch):
                self.base.set_epoch(epoch)
        with tempfile.TemporaryDirectory() as temporary:
            macro = self.config("unet", Path(temporary)/"macro")
            micro = self.config("unet", Path(temporary)/"micro")
            macro["training"].update(batch_size=3, grad_accumulation=1, limit_train_batches=None, max_grad_norm=1000.)
            micro["training"].update(batch_size=2, grad_accumulation=2, limit_train_batches=None, max_grad_norm=1000.)
            with patch("heightmap_image.training.ImageTerrainDataset", ThreeSamples):
                a = train_experiment(macro)
                b = train_experiment(micro)
            sa, sb = load_checkpoint(a["last_checkpoint"]), load_checkpoint(b["last_checkpoint"])
            self.assertEqual(sa["global_step"], 1)
            self.assertEqual(sb["global_step"], 1)
            self.assertEqual(sa["history"][0]["train_samples"], 3)
            self.assertEqual(sb["history"][0]["train_samples"], 3)
            self.assertAlmostEqual(sa["history"][0]["train_loss"], sb["history"][0]["train_loss"], places=5)
            torch.testing.assert_close(sa["model"]["denoiser.head.weight"], sb["model"]["denoiser.head.weight"],
                                       atol=2e-6, rtol=1e-4)

    def test_style_pairs_share_noise_timestep_dropout_and_have_finite_gradients(self):
        c = self.config("ddpm", "unused")
        c["training"]["style_consistency_weight"] = .05
        c["diffusion"]["cond_dropout"] = .5
        dataset = ImageTerrainDataset(self.data, "train", image_size=64, return_style_pair=True)
        batch = next(iter(DataLoader(dataset, batch_size=2)))
        system = build_system(c).train()
        torch.nn.init.normal_(system.denoiser.head.weight, std=.02)
        schedule = DiffusionSchedule(c["diffusion"]["timesteps"])
        with patch.object(system, "predict", wraps=system.predict) as predict:
            loss = _loss(system, schedule, batch, c, dataset.normalization, torch.device("cpu"),
                         "train", True, 1., torch.Generator().manual_seed(7))
        self.assertEqual(predict.call_count, 2)
        first_x, first_t, first_condition = predict.call_args_list[0].args
        second_x, second_t, second_condition = predict.call_args_list[1].args
        torch.testing.assert_close(first_x, second_x, atol=0., rtol=0.)
        torch.testing.assert_close(first_t, second_t)
        first_kept = first_condition["tokens"].abs().sum(dim=(1, 2)) > 0
        second_kept = second_condition["tokens"].abs().sum(dim=(1, 2)) > 0
        torch.testing.assert_close(first_kept, second_kept)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        grads = [p.grad for p in system.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))
        self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in grads))


if __name__ == "__main__":
    unittest.main()
