# Воспроизводимость и ограничения

## Локальные unit tests (не требуют музыкального материала)

Python 3.12. В среде проверки: NumPy 2.3.5, SciPy 1.17.0, numba 0.68.1, scikit-learn 1.8.0. Установите зависимости в отдельной виртуальной среде, затем из этой папки:

```sh
python -m pip install -r requirements-test.txt
python verify.py
```

Тесты запускаются в четырёх отдельных каталогах для исключения конфликтов flat imports. Они проверяют ограничения декодера, выбор атак, сохранение ledger, fallback, численную обработку движения и масок, недопущение ложного унисона и отдельные состояния. Не доказывают качество на песнях.

## Повторение исследовательских измерений

Эта ветка содержит извлечённые из исторических экспериментов исходники, результаты и собственные коэффициенты. Для точного повторения всех media-results **нужны входные features и локальные разрешённые технические аудио/видео с эталонной разметкой**. В этой поставке полные данные и all-in-one preprocessing не включены; не выдаём прошлые результаты за повторённый сегодня полный медиа-прогон.

- Audio: Basic Pitch ONNX nmp.onnx (SHA256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`), TabCNN GPFX (SHA256 `8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7`), FFmpeg, onnxruntime 1.23.2, librosa 0.11.0. Obtain via original licensed repositories [Basic Pitch](https://github.com/spotify/basic-pitch) and [TabCNN ONNX](https://huggingface.co/cstr/tabcnn-onnx), check license and digest. Upstream Basic Pitch benchmark adapter was pinned at `db77b7ccf1595fbadf21e0455b41f7887deb03b3`. 
- Audio exercises: [Guitar-TECHS](https://guitar-techs.github.io/) and its pinned mirror revision `4448053ced18e67a9f66bfab47ac2de3cc0b4521` as documented in reports; select named technical exercises, no commercial song excerpts. Consult `inputs/` for calibration, dev, test names and hashes. Original scripts expect `study/av`, sibling `chords/attack_data`, `state_features_full` and other derived feature folders. Port only on local working copies, no data in Git. The reports specify the recorded commands and protocol; missing intermediate features need regeneration before benchmarking. 
- Geometry: `geometry/joint_bp.py`, `joint_tc.py`, `joint_vision.py` and `region_video.py` work with local decoded observations; additional dependencies compatible OpenCV and MediaPipe, manually initialized board. Need actual synced frame timestamp and authorized labeled input. [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) is sparse, do not interpret the 469 labels as exhaustive audio note events.
- Optical: [Goldstein/Moses author data](https://shirgoldstein.wixsite.com/shirg/data) only named basic chromatic drills in `inputs/optical_transfer_manifest.json`; unchanged file hashes included, separate quiet calibration and physical lane calibration `optical/lanes.json`. Local user-authorized filenames in lane config, not recordings. Numeric reference timing/frequency files need to be supplied from authorized exercise annotations; original author GT has other content, do not copy it into Git. `synchronized_pitch_witness.py` and `synchronized_tabcnn_witness.py` derive private arrays. `alias_spectra.py KEY` and `rate_stress.py KEY` decode image strips first, then frequency matching; `rate_stress.py eval` and `unison_feature_stress.py` calculate aggregates. No actual live phone or polyphonic media test in these results.
- General: reports list hypotheses and negative results; input quality, reference timestamp alignment and independent label coverage must be checked before interpreting. If rerunning on a new base, record SHA, raw models hashes and dependency versions, retain the same evaluator and same underlying input for ablation.

Original technical studies are documented in the linked reports; data, third-party models and copyrighted or private media are deliberately not redistributed. 
