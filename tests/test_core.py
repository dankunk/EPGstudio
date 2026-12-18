"""Core non-GUI tests for EPG Studio I/O, dataset selection, feeding variables, and inference."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from epg_studio import dataset_selection, epg_io, feeding_vars, inference, metrics, training


REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_MODEL = REPO_ROOT / "models" / "261201_010808.segmenter.MasterModelv2.n=215" / "best_model.pt"


def _write_dummy_d01(path: Path, n_samples: int = 400, fs: float = 100.0) -> None:
    header = (
        f"Stylet+ binary\n"
        f"smpl.frq = {fs:g}\n"
        f"ch = 1\n"
    ).encode("latin-1")
    samples = np.sin(np.linspace(0.0, 20.0, n_samples)).astype("<f4")
    path.write_bytes(header + samples.tobytes())


class TestEpgIO(unittest.TestCase):
    def test_ana_roundtrip_and_comma_decimal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rec.ANA"
            p.write_text("1\t0,00\t0,10\n2\t10,50\t-0,25\n2\t10,50\t-0,25\n12\t20,00\t0\n", encoding="utf-8")
            ana = epg_io.read_ana(str(p))
            self.assertEqual([pt.code for pt in ana.points], [1, 2, 12])
            self.assertAlmostEqual(ana.points[1].time_sec, 10.50, places=2)
            self.assertAlmostEqual(ana.points[1].voltage, -0.25, places=2)

            out = Path(tmp) / "out.ANA"
            epg_io.write_ana(str(out), ana.points, end_time_sec=25.0)
            ana2 = epg_io.read_ana(str(out))
            self.assertEqual([pt.code for pt in ana2.points], [1, 2, 12])
            self.assertAlmostEqual(ana2.points[-1].time_sec, 25.0, places=2)

    def test_scan_recordings_pairing_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cond_dir = root / "condA" / "sess1"
            ana_dir = root / "condA_ANA"
            cond_dir.mkdir(parents=True)
            ana_dir.mkdir(parents=True)

            _write_dummy_d01(cond_dir / "trial1-ch1.D01")
            _write_dummy_d01(cond_dir / "trial1-ch1.D02")
            # Session log should not be treated as a signal file
            (cond_dir / "trial1_log.txt").write_text("session started\nnotes\n", encoding="utf-8")
            # Pred file must never be paired as ground truth
            (cond_dir / "trial1-ch1_pred.ANA").write_text("1\t0.00\t0\n12\t8.00\t0\n", encoding="utf-8")
            # Trailing underscore ground truth in <ancestor>_ANA (2 levels up)
            (ana_dir / "trial1-ch1_.ANA").write_text("1\t0.00\t0\n2\t2.00\t0\n12\t8.00\t0\n", encoding="utf-8")

            rep = epg_io.scan_recordings([str(root)], recursive=True)
            self.assertEqual(len(rep.recordings), 1)
            self.assertEqual(len(rep.unmatched_signals), 0)
            rec = rep.recordings[0]
            self.assertEqual(len(rec.signal_paths), 2)
            self.assertTrue(rec.ana_path.endswith("trial1-ch1_.ANA"))
            self.assertAlmostEqual(rec.fs, 100.0)

    def test_dense_roundtrip_and_rules(self):
        pts = [
            epg_io.AnnotationPoint(1, 0.0),
            epg_io.AnnotationPoint(2, 2.0),
            epg_io.AnnotationPoint(8, 4.0),
            epg_io.AnnotationPoint(2, 6.0),
            epg_io.AnnotationPoint(12, 8.0),
        ]
        self.assertEqual(epg_io.check_rules(pts), [])
        dense = epg_io.points_to_dense(pts, n_samples=800, fs=100.0)
        self.assertEqual(len(dense), 800)
        back = epg_io.dense_to_points(dense, fs=100.0)
        self.assertEqual([p.code for p in back], [1, 2, 8, 2, 12])

        bad = [epg_io.AnnotationPoint(5, 0.0), epg_io.AnnotationPoint(12, 5.0)]
        viols = epg_io.check_rules(bad)
        self.assertGreaterEqual(len(viols), 2)

    def test_hourly_sequence_loads_all_hours_without_cap(self):
        import fnmatch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 30 hourly files (.D01 .. .D30) must all be detected and concatenated
            for h in range(1, 31):
                _write_dummy_d01(root / f"longrec.D{h:02d}", n_samples=200, fs=100.06)
            paths, idx = epg_io.hourly_sequence(str(root / "longrec.D01"))
            self.assertEqual(len(paths), 30)
            self.assertEqual(idx, 0)
            self.assertEqual([epg_io.hour_number(p) for p in paths], list(range(1, 31)))
            self.assertAlmostEqual(epg_io.read_recording_fs(paths), 100.06, places=2)
            v = epg_io.read_signal_files(paths)
            self.assertEqual(len(v), 6000)

        # Generic file dialog filter matches arbitrary hour numbers without matching .ANA / .acq
        flt = epg_io.signal_file_dialog_filter()
        globs = flt.split("(")[1].split(")")[0].split()
        for fname in ("rec.D01", "rec.D09", "rec.D30", "rec.D100", "rec.A30", "rec.csv"):
            self.assertTrue(any(fnmatch.fnmatch(fname, g) for g in globs), f"{fname} should match filter")
        for fname in ("rec.ANA", "rec.acq", "notes.docx"):
            self.assertFalse(any(fnmatch.fnmatch(fname, g) for g in globs), f"{fname} should not match filter")

    def test_default_waveforms_d_and_end_configuration(self):
        orig = epg_io.waveforms()
        try:
            epg_io.set_waveforms(epg_io.default_waveforms())
            w_d = epg_io.get_waveform(11)
            self.assertIsNotNone(w_d)
            self.assertIn("psyllid", w_d.desc.lower())
            self.assertEqual(w_d.train_as, epg_io.TRAIN_IGNORE)

            w_end = epg_io.get_waveform(12)
            self.assertIsNotNone(w_end)
            self.assertEqual(w_end.name, "End")
            self.assertEqual(w_end.key, "F12")
            self.assertTrue(w_end.button)
            self.assertEqual(w_end.train_as, epg_io.TRAIN_IGNORE)
            self.assertEqual(epg_io.default_end_code(), 12)

            # Changing End code to 99 updates default_end_code()
            custom = [epg_io.WaveformDef(**{**w.to_dict(), "code": 99}) if w.code == 12 else w for w in epg_io.default_waveforms()]
            epg_io.set_waveforms(custom)
            self.assertEqual(epg_io.default_end_code(), 99)
            self.assertEqual(epg_io.end_waveform().code, 99)
        finally:
            epg_io.set_waveforms(orig)


class TestDatasetSelection(unittest.TestCase):
    def test_filter_and_split_determinism(self):
        recs = [
            epg_io.Recording(name=f"r{i}", signal_paths=[f"/tmp/dsA/r{i}.D01"])
            for i in range(6)
        ] + [
            epg_io.Recording(name=f"s{i}", signal_paths=[f"/tmp/dsB/s{i}.D01"])
            for i in range(4)
        ]
        flt = dataset_selection.DatasetFilter(exclude_datasets=["dsB"], exclude_names={"r0"})
        kept = dataset_selection.filter_recordings(recs, flt)
        self.assertEqual([r.name for r in kept], ["r1", "r2", "r3", "r4", "r5"])

        tr1, va1, te1 = dataset_selection.train_val_test_split(recs, val_fraction=0.2, test_fraction=0.2, seed=42)
        tr2, va2, te2 = dataset_selection.train_val_test_split(recs, val_fraction=0.2, test_fraction=0.2, seed=42)
        self.assertEqual([r.uid for r in tr1], [r.uid for r in tr2])
        self.assertEqual([r.uid for r in va1], [r.uid for r in va2])
        self.assertEqual([r.uid for r in te1], [r.uid for r in te2])
        all_uids = [r.uid for r in tr1 + va1 + te1]
        self.assertEqual(len(all_uids), len(set(all_uids)))

    def test_generic_root_grouping_stratum_and_session_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "epg_study"
            rec_a = epg_io.Recording(name="r1", signal_paths=[str(root / "TreatmentA" / "sess1" / "run1-ch1.D01")])
            rec_b = epg_io.Recording(name="r2", signal_paths=[str(root / "TreatmentB" / "run2-ch2.D01")])
            rec_c = epg_io.Recording(name="r3", signal_paths=[str(root / "TreatmentB" / "run2-ch3.D01")])

            self.assertEqual(dataset_selection.dataset_group_for(rec_a, roots=[str(root)]), "TreatmentA")
            self.assertEqual(dataset_selection.dataset_group_for(rec_b, roots=[str(root)]), "TreatmentB")
            self.assertEqual(dataset_selection.dataset_group_for(rec_a), "sess1")
            self.assertEqual(dataset_selection.stratum_for(rec_a, roots=[str(root)]), "TreatmentA/sess1")
            self.assertEqual(dataset_selection.stratum_for(rec_b, roots=[str(root)]), "TreatmentB")
            self.assertEqual(
                dataset_selection.split_key_for(rec_b, group_by="session", roots=[str(root)]),
                dataset_selection.split_key_for(rec_c, group_by="session", roots=[str(root)]),
            )


class TestFeedingVariables(unittest.TestCase):
    def test_compute_overall_discrete_cumulative_and_exports(self):
        pts = [
            epg_io.AnnotationPoint(1, 0.0),
            epg_io.AnnotationPoint(2, 120.0),
            epg_io.AnnotationPoint(8, 240.0),
            epg_io.AnnotationPoint(2, 248.0),
            epg_io.AnnotationPoint(4, 600.0),
            epg_io.AnnotationPoint(5, 720.0),
            epg_io.AnnotationPoint(1, 2400.0),
            epg_io.AnnotationPoint(2, 3700.0),
            epg_io.AnnotationPoint(12, 7200.0),
        ]
        src = feeding_vars.AnnotationSource(name="sample_rec", points=pts, fs=100.0, dataset="Demo", treatment="Ctrl")

        res = feeding_vars.compute_feeding_variables([src], feeding_vars.FeedingVarConfig(temporal_mode="overall"))
        self.assertEqual(len(res.long_df), 126)
        self.assertEqual(res.wide_rows_df.shape[0], 1)
        self.assertEqual(res.wide_cols_df.shape[0], 126)

        res_disc = feeding_vars.compute_feeding_variables([src], feeding_vars.FeedingVarConfig(temporal_mode="discrete"))
        self.assertGreater(len(res_disc.long_df), 0)
        res_cum = feeding_vars.compute_feeding_variables([src], feeding_vars.FeedingVarConfig(temporal_mode="cumulative"))
        self.assertGreater(len(res_cum.long_df), 0)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = feeding_vars.export_csv(res.wide_rows_df, Path(tmp) / "out.csv")
            xlsx_path = feeding_vars.export_xlsx(res, Path(tmp) / "out.xlsx", view="wide_rows")
            self.assertTrue(os.path.isfile(csv_path))
            self.assertTrue(os.path.isfile(xlsx_path))
            self.assertGreater(os.path.getsize(xlsx_path), 0)


class TestShippedModelInference(unittest.TestCase):
    def test_bundled_master_model_sanitized_and_predicts(self):
        self.assertTrue(SHIPPED_MODEL.is_file(), f"Shipped model missing: {SHIPPED_MODEL}")
        cfg_path = SHIPPED_MODEL.parent / "training_config.json"
        raw_cfg = cfg_path.read_text(encoding="utf-8")
        cfg = json.loads(raw_cfg)
        payload = torch.load(str(SHIPPED_MODEL), map_location="cpu", weights_only=False)
        for forbidden in ("Users", "Master_EPGdataset", "DK_LD", "DK_LL", "CannabisAphid"):
            self.assertNotIn(forbidden, raw_cfg)
            self.assertNotIn(forbidden, json.dumps(payload.get("config", {})))
        self.assertEqual(cfg.get("n_recordings"), 215)
        info = inference.describe_run(str(SHIPPED_MODEL.parent))
        self.assertIn("215 recordings", info.details)

        pred = inference.load_predictor(str(SHIPPED_MODEL), device="cpu")
        self.assertEqual(pred.kind, "segmenter")
        sig = np.sin(np.linspace(0.0, 50.0, 2000)).astype(np.float32) * 0.4
        dense = pred.predict_dense(sig)
        self.assertEqual(dense.shape, (2000,))
        self.assertTrue(np.all((dense >= 0) & (dense < epg_io.NUM_CLASSES)))

        m = metrics.evaluate(dense, np.zeros_like(dense), fs=100.0)
        self.assertIn("overlap_rate", m)
        self.assertIn("grammar_compliance", m)

    def test_finetune_from_sanitized_checkpoint_without_original_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            out_dir = Path(tmp) / "models"
            data_dir.mkdir()
            out_dir.mkdir()
            recs = []
            for idx in range(4):
                sig_p = data_dir / f"syn_{idx}.D01"
                ana_p = data_dir / f"syn_{idx}.ANA"
                _write_dummy_d01(sig_p, n_samples=2500, fs=100.0)
                ana_p.write_text("1\t0.00\t0.00\n2\t8.00\t0.10\n8\t15.00\t-0.20\n2\t19.00\t0.05\n12\t25.00\t0\n", encoding="utf-8")
                recs.append(epg_io.Recording(name=f"syn_{idx}", signal_paths=[str(sig_p)], ana_path=str(ana_p), fs=100.0))

            cfg = training.SegTrainConfig(
                epochs=1,
                batch_size=2,
                crop_sec=16.0,
                steps_per_epoch=2,
                split_mode="recording",
                calibrate_decoder=False,
                num_workers=0,
            )
            best_path, summary = training.train_segmenter(
                recs,
                cfg,
                str(out_dir),
                run_name="ft_test",
                device="cpu",
                init_from=str(SHIPPED_MODEL),
            )
            self.assertTrue(os.path.isfile(best_path))
            self.assertEqual(summary["best_epoch"], 1)
            ft_pred = inference.load_predictor(best_path, device="cpu")
            self.assertEqual(ft_pred.kind, "segmenter")


if __name__ == "__main__":
    unittest.main()
