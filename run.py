"""Safe entry point for verification, saved-model replay and results preview; training requires an explicit command."""
import argparse
from pathlib import Path
from evaluate import verify_results

def replay(project, source):
    import json
    import tempfile
    import pandas as pd
    import xgboost as xgb
    from data import file_stamp, prepare_batches, sha256
    from evaluate import compare_replay, score_batches
    from features import HORIZONS, feature_names

    inputs = project / 'outputs'
    model_dir = source / 'models'
    manifest = json.loads((source / 'run_manifest.json').read_text())
    if manifest['status'] != 'complete_baselines_passed':
        raise ValueError('Expected a completed reference run')
    if manifest['xgboost_version'] != xgb.__version__:
        raise ValueError('Use the XGBoost version recorded in the reference run')
    for year in range(2017, 2022):
        stamp = file_stamp(inputs / f'sd_{year}.pkl')
        if any(stamp[k] != manifest['input_stamps'][str(year)][k] for k in ('size', 'mtime_ns')):
            raise ValueError(f'Yearly cache changed since the reference run: {year}')
    sensors = pd.read_csv(source / 'selected_sensors.csv', dtype=str).ID.tolist()
    audited = pd.read_csv(inputs / 'audit_100_seed42' / 'selected_sensors_seed42.csv', dtype=str).ID.tolist()
    if len(set(sensors)) != 100 or sorted(sensors) != sorted(audited):
        raise ValueError('Saved and audited sensor selections differ')
    for variant in ('A', 'B'):
        for horizon in HORIZONS:
            model = model_dir / f'xgb_{variant}_h{horizon}.ubj'
            meta = json.loads(model.with_suffix('.json').read_text())
            if meta['features'] != feature_names(horizon, variant) or meta['sha256'] != sha256(model):
                raise ValueError(f'Model features or hash differ: {model}')
    lanes = pd.read_csv(inputs / 'sd_meta.csv', dtype={'ID': str}).set_index('ID').Lanes.astype(float)
    print('[PASS] 100 audited sensors and six saved XGBoost models', flush=True)
    with tempfile.TemporaryDirectory(prefix='trafficcast_replay_', dir=inputs) as temp:
        out = Path(temp)
        counts = prepare_batches(out, inputs, sensors, lanes)
        if any(counts[k] != manifest['split_counts'][k] for k in ('train', 'validation', 'test')):
            raise ValueError(f'Split counts differ: {counts}')
        result, quarters = score_batches(out, model_dir, 'test', HORIZONS)
        compare_replay(result, source / 'multiyear_results.csv', ['subset', 'method', 'horizon'])
        prepare_batches(out, inputs, sensors, lanes, stress=True)
        _, stress = score_batches(out, model_dir, 'stress', HORIZONS)
        compare_replay(pd.concat([quarters, stress]), source / 'multiyear_quarters.csv',
                       ['period', 'method', 'horizon'])
    print('[PASS] Stage 2 saved-model replay', flush=True)


def train_lgb(project):
    import json
    import shutil
    import tempfile
    from datetime import datetime, timezone
    import lightgbm
    import pandas as pd
    from data import file_stamp, prepare_batches, sha256
    from evaluate import score_batches
    from features import HORIZONS
    from models import fit_saved_lightgbm

    inputs = project / 'outputs'
    audit = inputs / 'audit_100_seed42'
    sensors = sorted(pd.read_csv(audit / 'selected_sensors_seed42.csv', dtype=str).ID.tolist())
    if len(sensors) != 100 or len(set(sensors)) != 100:
        raise ValueError('Expected exactly 100 audited sensor IDs')
    lanes = pd.read_csv(inputs / 'sd_meta.csv', dtype={'ID': str}).set_index('ID').Lanes.astype(float)
    reference = audit / 'multiyear_results_seed42.csv'
    expected = pd.read_csv(reference)
    expected = expected[expected.method.isin(
        ['Persistence', 'Same time last week', 'LightGBM A', 'LightGBM B'])]
    keys = ['subset', 'method', 'horizon']
    if len(expected) != 24 or expected.duplicated(keys).any():
        raise ValueError('Incomplete or duplicate LightGBM reference rows')
    if not expected.loc[expected.subset.eq('all days'), 'rows'].eq(10184128).all():
        raise ValueError('Reference CSV does not match the 100-sensor test row count')
    if shutil.disk_usage(inputs).free < 10 * 1024**3:
        raise RuntimeError('Stage 4 needs at least 10 GiB of free space for feature batches')
    stamps = {year: file_stamp(inputs / f'sd_{year}.pkl') for year in range(2017, 2022)}
    name = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S%fZ')
    out = inputs / 'lgb_n100_seed42_consolidated' / name
    model_dir = out / 'models'
    model_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({'ID': sensors}).to_csv(out / 'selected_sensors.csv', index=False)
    manifest = dict(status='running', n=100, seed=42, lightgbm_version=lightgbm.__version__,
                    input_stamps=stamps, reference_sha256=sha256(reference))
    manifest_path = out / 'run_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'[output] {out}', flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix='trafficcast_lgb_', dir=inputs) as temp:
            work = Path(temp)
            counts = prepare_batches(work, inputs, sensors, lanes, include_training=True)
            if tuple(counts[k] for k in ('train', 'validation', 'test')) != (17948777, 2638611, 10184128):
                raise ValueError(f'Unexpected split counts: {counts}')
            manifest['split_counts'] = counts
            fit_saved_lightgbm(work, model_dir, counts, HORIZONS)
            results, quarters = score_batches(work, model_dir, 'test', HORIZONS, engine='lgb')
            results.to_csv(out / 'multiyear_results.csv', index=False)
            comparison = results.merge(expected, on=keys, how='outer',
                                       suffixes=('_new', '_archived'), validate='one_to_one')
            for metric in ('RMSE', 'MAE', 'NRMSE_median'):
                comparison[f'{metric}_difference'] = comparison[f'{metric}_new'] - comparison[f'{metric}_archived']
            comparison.to_csv(out / 'reference_comparison.csv', index=False)
            if not comparison.rows_new.eq(comparison.rows_archived).all():
                raise ValueError('Archived evaluation keys or counts differ')
            baselines = comparison[comparison.method.isin(['Persistence', 'Same time last week'])]
            if not baselines.RMSE_difference.abs().lt(1e-4).all():
                raise ValueError('Archived baseline RMSE differs')
            largest = comparison.RMSE_difference.abs().max()
            print(f'[comparison] Maximum absolute RMSE difference: {largest:.8f}', flush=True)
            counts['stress'] = prepare_batches(work, inputs, sensors, lanes, stress=True)['stress']
            _, stress = score_batches(work, model_dir, 'stress', HORIZONS, engine='lgb')
            pd.concat([quarters, stress]).to_csv(out / 'multiyear_quarters.csv', index=False)
        manifest.update(status='complete', max_absolute_rmse_difference=float(largest),
                        model_hashes={p.name: sha256(p) for p in model_dir.glob('*.txt')})
    except BaseException:
        manifest['status'] = 'interrupted_or_failed'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'[done] Stage 4 LightGBM training and evaluation saved to {out}', flush=True)



def export_dashboard(project, source, destination, results_file):
    """Replay saved LightGBM B; export hourly origins after full-test checks."""
    import json
    import shutil
    import tempfile
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from data import prepare_batches, file_stamp, sha256
    from features import HORIZONS, feature_names

    inputs = project / 'outputs'
    manifest = json.loads((source / 'run_manifest.json').read_text())
    if manifest.get('status') != 'complete' or (manifest.get('n'), manifest.get('seed')) != (100, 42):
        raise ValueError('Expected completed 100-sensor, seed-42 LightGBM run')
    if manifest['lightgbm_version'] != lgb.__version__:
        raise ValueError('Use the LightGBM version recorded in run_manifest.json')
    sensors = pd.read_csv(source / 'selected_sensors.csv', dtype=str).ID.tolist()
    audited = pd.read_csv(inputs / 'audit_100_seed42/selected_sensors_seed42.csv', dtype=str).ID.tolist()
    if len(sensors) != 100 or len(set(sensors)) != 100 or sorted(sensors) != sorted(audited):
        raise ValueError('Saved and audited 100-sensor selections differ')
    for year in (2017, 2018, 2019):
        stamp = file_stamp(inputs / f'sd_{year}.pkl')
        if any(stamp[k] != manifest['input_stamps'][str(year)][k] for k in ('size', 'mtime_ns')):
            raise ValueError(f'Yearly input cache changed: {year}')
    models = {}
    for h in HORIZONS:
        path = source / 'models' / f'lgb_B_h{h}.txt'
        if sha256(path) != manifest['model_hashes'][path.name]:
            raise ValueError(f'Model hash mismatch: {path.name}')
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != feature_names(h, 'B'):
            raise ValueError(f'Model feature order mismatch: {h}')
        models[h] = model
    meta = pd.read_csv(inputs / 'sd_meta.csv', dtype={'ID': str})
    meta = meta.loc[meta.ID.isin(sensors), ['ID', 'Lat', 'Lng', 'Fwy', 'Direction', 'Lanes']].copy()
    meta.columns = ['sensor_id', 'lat', 'lng', 'fwy', 'direction', 'lanes']
    if len(meta) != 100 or meta.sensor_id.duplicated().any():
        raise ValueError('Incomplete sensor metadata')
    if not (np.isfinite(meta[['lat','lng']].to_numpy()).all() and
            meta.lat.between(-90,90).all() and meta.lng.between(-180,180).all()):
        raise ValueError('Invalid coordinates')
    lanes = meta.set_index('sensor_id').lanes.astype(float)
    if destination.exists():
        raise FileExistsError(f'Output already exists: {destination}. Choose a new --output directory.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(source / 'multiyear_results.csv')
    comparison = verify_results(results_file)
    expected_methods = {'Persistence','Same time last week','SES','LightGBM A','LightGBM B','XGBoost A','XGBoost B'}
    if len(comparison) != 42 or set(comparison.method) != expected_methods:
        raise ValueError('Expected the verified 42-row, seven-method comparison CSV')
    overlap = comparison[comparison.method.isin(reference.method.unique())].merge(
        reference, on=['subset','method','horizon'], how='outer', indicator=True,
        suffixes=('_table','_run'), validate='one_to_one')
    if len(overlap) != 24 or not overlap['_merge'].eq('both').all() or not overlap.rows_table.eq(overlap.rows_run).all():
        raise ValueError('Comparison table keys or counts differ from LightGBM run')
    for metric in ['RMSE','MAE','NRMSE_median']:
        if not np.allclose(overlap[metric+'_table'], overlap[metric+'_run'], rtol=0, atol=1e-4):
            raise ValueError('Comparison table differs from saved LightGBM results')
    totals = {}
    hourly, coverage = [], []
    checks = []
    with tempfile.TemporaryDirectory(prefix='trafficcast_dashboard_', dir=destination.parent) as temp:
        work = Path(temp)
        counts = prepare_batches(work, inputs, sensors, lanes)
        if counts['test'] != 10184128 or any(counts[k] != manifest['split_counts'][k] for k in ('train','validation','test')):
            raise ValueError(f'Split counts differ: {counts}')
        for path in sorted((work / 'batches/test').glob('*.pkl')):
            df = pd.read_pickle(path)
            ids = df.sensor_id.astype(str)
            for sensor, n in ids.value_counts().items():
                coverage.append(dict(sensor_id=sensor, evaluated_rows=int(n),
                                     scheduled_rows=365*24*12, coverage_pct=100*n/(365*24*12)))
            for h in HORIZONS:
                y = df[f'y_{h}'].to_numpy(dtype=float)
                predictions = {'LightGBM B': models[h].predict(df[feature_names(h, 'B')], num_threads=4),
                               'Persistence': df.flow_now.to_numpy(dtype=float),
                               'Same time last week': df[f'seasonal_{h}'].to_numpy(dtype=float)}
                for subset, mask in [('all days', np.ones(len(df), dtype=bool)),
                                     ('non-holiday', df[f'clean_{h}'].to_numpy(dtype=bool))]:
                    for method, pred in predictions.items():
                        error = y[mask] - pred[mask]
                        total = totals.setdefault((subset, method, h), [0, 0., 0.])
                        total[0] += len(error)
                        total[1] += float(np.sum(error**2))
                        total[2] += float(np.sum(np.abs(error)))
                mask = df.time.dt.minute.eq(0).to_numpy()
                hourly.append(pd.DataFrame(dict(time=df.time.to_numpy()[mask], sensor_id=ids.to_numpy()[mask],
                    horizon=h, actual=y[mask], pred=predictions['LightGBM B'][mask],
                    persistence=predictions['Persistence'][mask], last_week=predictions['Same time last week'][mask])))
            print(f'[dashboard export] {path.name}', flush=True)
        for (subset, method, h), (n, sse, sae) in totals.items():
            ref = reference[(reference.subset == subset) & (reference.method == method) & (reference.horizon == h)]
            rmse, mae = float(np.sqrt(sse/n)), sae/n
            if len(ref) != 1 or int(ref.iloc[0].rows) != n:
                raise ValueError('Reference keys or row counts differ')
            if not np.allclose([rmse,mae], ref.iloc[0][['RMSE','MAE']].to_numpy(dtype=float), rtol=0, atol=1e-4):
                raise ValueError(f'Reference metrics differ: {subset}, {method}, {h}')
            checks.append(dict(subset=subset, method=method, horizon=h, rows=n, RMSE=rmse, MAE=mae))
        export = work / 'export'
        export.mkdir()
        snapshots = pd.concat(hourly, ignore_index=True)
        snapshots.to_csv(export / 'dashboard_predictions.csv.gz', index=False)
        meta.to_csv(export / 'dashboard_sensors.csv', index=False)
        pd.DataFrame(coverage).to_csv(export / 'dashboard_coverage.csv', index=False)
        pd.DataFrame(checks).to_csv(export / 'reproduction_checks.csv', index=False)
        comparison.to_csv(export / 'comparison.csv', index=False)
        shutil.copy2(source / 'multiyear_results.csv', export / 'multiyear_results.csv')
        shutil.copy2(source / 'multiyear_quarters.csv', export / 'multiyear_quarters.csv')
        record = dict(status='complete', n_sensors=100, seed=42, model='LightGBM B',
            source_run=str(source), sensor_ids=sensors, model_hashes=manifest['model_hashes'],
            test_rows=counts['test'], snapshot_rows=len(snapshots), snapshot_frequency='hourly origins',
            metric_scope='full retained five-minute evaluation rows',
            clock='Source clock; timezone interpretation remains undocumented',
            files={p.name: sha256(p) for p in export.iterdir()})
        (export / 'dashboard_manifest.json').write_text(json.dumps(record, indent=2))
        from dashboard import load_data
        load_data(export)
        # Rename only after all checks pass; avoids publishing a partial export.
        export.rename(destination)
    print('[PASS] 18 full-test metric rows reproduce saved results', flush=True)
    print(f'[saved dashboard data] {destination}', flush=True)


def explain_sample(sample, models):
    """Native path-dependent TreeSHAP for regression; never fits a model."""
    import numpy as np
    import pandas as pd
    from features import HORIZONS, feature_names
    records, contributions, summaries = [], [], []
    errors = {}
    sample = sample.reset_index(drop=True).copy()
    sample['sample_id'] = [f'example_{i:04d}' for i in range(len(sample))]
    for h in HORIZONS:
        columns = feature_names(h, 'B')
        x = sample[columns]
        model = models[h]
        if model.feature_name() != columns:
            raise ValueError('Feature order differs from saved model')
        pred = np.asarray(model.predict(x, num_threads=4))
        raw = np.asarray(model.predict(x, raw_score=True, num_threads=4))
        values = np.asarray(model.predict(x, pred_contrib=True, num_threads=4))
        if values.shape != (len(sample), len(columns)+1) or not np.isfinite(values).all():
            raise ValueError('Invalid SHAP contribution matrix')
        # The current regression objective has an identity link.
        if not np.allclose(pred, raw, atol=1e-6, rtol=0):
            raise ValueError('Expected identity-link regression: raw score differs from prediction')
        errors[h] = float(np.max(np.abs(values.sum(axis=1)-pred)))
        if errors[h] > 1e-5:
            raise ValueError(f'SHAP additivity check failed: {h} min, error {errors[h]}')
        rec = sample[['sample_id','sensor_id','time']].copy()
        rec['horizon'] = h
        rec['actual'] = sample[f'y_{h}'].to_numpy()
        rec['prediction'] = pred
        rec['base_value'] = values[:,-1]
        records.append(rec)
        for j, feature in enumerate(columns):
            contributions.append(pd.DataFrame({'sample_id':sample.sample_id, 'horizon':h,
                'feature':feature, 'feature_value':x[feature].to_numpy(), 'shap_value':values[:,j]}))
            summaries.append(dict(horizon=h, feature=feature, mean_abs_shap=float(np.abs(values[:,j]).mean()),
                                  mean_shap=float(values[:,j].mean()), sample_rows=len(sample)))
        print(f'[SHAP] {h} min | {len(sample)} rows | max additivity error {errors[h]:.3g}', flush=True)
    return pd.concat(records, ignore_index=True), pd.concat(contributions, ignore_index=True), pd.DataFrame(summaries), errors


def export_shap(project, source, folder):
    """Add a separate, verified explanation sample to the existing dashboard export."""
    import json
    import tempfile
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from data import prepare_batches, file_stamp, sha256
    from features import HORIZONS, feature_names
    from dashboard import load_data, load_shap

    # Validates the existing export before any expensive work.
    observations, meta = load_data(folder)
    del observations
    destination = folder / 'shap'
    if destination.exists():
        raise FileExistsError(f'SHAP export already exists: {destination}. Existing results were not changed.')
    dm = json.loads((folder/'dashboard_manifest.json').read_text())
    manifest = json.loads((source/'run_manifest.json').read_text())
    if manifest.get('status') != 'complete' or (manifest.get('n'),manifest.get('seed')) != (100,42):
        raise ValueError('Expected completed 100-sensor LightGBM reference run')
    if manifest['lightgbm_version'] != lgb.__version__:
        raise ValueError('Use the LightGBM version recorded in the reference run')
    inputs = project/'outputs'
    sensors = sorted(pd.read_csv(source/'selected_sensors.csv', dtype=str).ID.tolist())
    audited = sorted(pd.read_csv(inputs/'audit_100_seed42/selected_sensors_seed42.csv', dtype=str).ID.tolist())
    if len(sensors) != 100 or len(set(sensors)) != 100 or sensors != audited or sensors != sorted(meta.sensor_id):
        raise ValueError('Dashboard, saved-run and audited sensors differ')
    for year in (2017,2018,2019):
        stamp = file_stamp(inputs/f'sd_{year}.pkl')
        if any(stamp[k] != manifest['input_stamps'][str(year)][k] for k in ('size','mtime_ns')):
            raise ValueError(f'Input cache differs: {year}')
    models, hashes = {}, {}
    for h in HORIZONS:
        path = source/'models'/f'lgb_B_h{h}.txt'
        hashes[path.name] = sha256(path)
        if hashes[path.name] != manifest['model_hashes'][path.name] or hashes[path.name] != dm['model_hashes'][path.name]:
            raise ValueError('SHAP and dashboard must use exactly the same saved model')
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != feature_names(h,'B'):
            raise ValueError('Saved-model feature names differ')
        models[h] = model
    lanes = meta.set_index('sensor_id').lanes.astype(float)
    with tempfile.TemporaryDirectory(prefix='trafficcast_shap_', dir=folder) as temp:
        work = Path(temp)
        counts = prepare_batches(work,inputs,sensors,lanes)
        if counts['test'] != dm['test_rows'] or any(counts[k] != manifest['split_counts'][k] for k in ('train','validation','test')):
            raise ValueError('Rebuilt split counts differ')
        samples, seen = [], set()
        for path in sorted((work/'batches/test').glob('*.pkl')):
            frame = pd.read_pickle(path)
            for sensor, group in frame.groupby('sensor_id', observed=True, sort=True):
                sensor = str(sensor)
                if sensor in seen or len(group) < 30:
                    raise ValueError('Expected one complete batch per sensor with at least 30 rows')
                seen.add(sensor)
                # Stable per-sensor RNG; selected without inspecting predictions/errors.
                rng = np.random.default_rng(np.random.SeedSequence([2026, sensors.index(sensor)]))
                group = group.sort_values('time')
                samples.append(group.iloc[rng.choice(len(group),size=30,replace=False)].copy())
            print(f'[SHAP sample] {len(seen)}/100 sensors', flush=True)
        if seen != set(sensors):
            raise ValueError('Incomplete explanation sensor set')
        sample = pd.concat(samples, ignore_index=True)
        sample['sensor_id'] = sample.sensor_id.astype(str)
        sample = sample.sort_values(['sensor_id','time']).reset_index(drop=True)
        if len(sample) != 3000 or sample.duplicated(['sensor_id','time']).any():
            raise ValueError('Unexpected explanation sample')
        rows, values, summary, errors = explain_sample(sample,models)
        matched = 0
        for chunk in pd.read_csv(folder/'dashboard_predictions.csv.gz',dtype={'sensor_id':str},parse_dates=['time'],chunksize=100000):
            overlap = rows.merge(chunk[['sensor_id','time','horizon','actual','pred']],
                on=['sensor_id','time','horizon'],suffixes=('_shap','_dashboard'),validate='one_to_one')
            if not np.allclose(overlap.prediction,overlap.pred,rtol=0,atol=1e-4) or not np.allclose(overlap.actual_shap,overlap.actual_dashboard,rtol=0,atol=1e-4):
                raise ValueError('Sample predictions or observations differ from the verified dashboard')
            matched += len(overlap)
        if matched == 0:
            raise ValueError('No sampled hourly rows could be cross-checked with the dashboard')
        print(f'[PASS] {matched} sampled horizon rows match the verified hourly export',flush=True)
        export = work/'export'
        export.mkdir()
        rows.to_csv(export/'shap_examples.csv.gz',index=False)
        values.to_csv(export/'shap_values.csv.gz',index=False)
        summary.to_csv(export/'shap_summary.csv',index=False)
        record = dict(status='complete', model='LightGBM B', n_sensors=100, model_seed=42,
            sampling_seed=2026, rows_per_sensor=30, sample_rows=3000, horizons=HORIZONS,
            sampling='30 retained five-minute 2019 rows per sensor, uniform without replacement; same rows across horizons',
            scope='Equal-sensor descriptive sample, not the full-test row-weighted distribution',
            method='LightGBM native pred_contrib=True; path-dependent TreeSHAP',
            output_units='vehicles per five-minute interval', lightgbm_version=lgb.__version__,
            model_hashes=hashes, dashboard_manifest_sha256=sha256(folder/'dashboard_manifest.json'),
            max_additivity_error=errors, hourly_crosscheck_rows=matched, sensor_ids=sensors,
            files={p.name:sha256(p) for p in export.iterdir()})
        (export/'shap_manifest.json').write_text(json.dumps(record,indent=2))
        load_shap(folder, export)
        export.rename(destination)
    print('[PASS] SHAP model identity, sample and additivity checks',flush=True)
    print(f'[saved SHAP] {destination}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['verify','preview','replay-xgb','replay-ses','train-lgb','export-dashboard','dashboard','export-shap'])
    p.add_argument('--results',type=Path,default=Path(__file__).parent/'results'/'comparison.csv')
    p.add_argument('--output',type=Path,default=Path('results_preview.html'))
    p.add_argument('--project-root', type=Path)
    p.add_argument('--reference-run', type=Path)
    p.add_argument('--dashboard-data', type=Path, default=Path(__file__).parent/'dashboard_data')
    args=p.parse_args()
    if args.command == 'export-shap':
        if args.project_root is None or args.reference_run is None:
            p.error('export-shap requires --project-root and --reference-run')
        export_shap(args.project_root.resolve(), args.reference_run.resolve(), args.dashboard_data.resolve())
        return
    if args.command == 'export-dashboard':
        if args.project_root is None or args.reference_run is None:
            p.error('export-dashboard requires --project-root and --reference-run')
        destination = args.dashboard_data if args.output == Path('results_preview.html') else args.output
        export_dashboard(args.project_root.resolve(), args.reference_run.resolve(), destination.resolve(), args.results.resolve())
        return
    if args.command == 'dashboard':
        from dashboard import build_app
        build_app(args.dashboard_data.resolve()).run(host='127.0.0.1', port=8050, debug=False)
        return
    if args.command == 'train-lgb':
        if args.project_root is None:
            p.error('train-lgb requires --project-root')
        train_lgb(args.project_root.resolve())
        return
    if args.command == 'replay-ses':
        if args.project_root is None or args.reference_run is None:
            p.error('replay-ses requires --project-root and --reference-run')
        from evaluate import replay_ses
        replay_ses(args.project_root.resolve() / 'outputs', args.reference_run.resolve())
        return
    if args.command == 'replay-xgb':
        if args.project_root is None or args.reference_run is None:
            p.error('replay-xgb requires --project-root and --reference-run')
        replay(args.project_root.resolve(), args.reference_run.resolve())
        return
    frame=verify_results(args.results)
    print(f'[PASS] {len(frame)} result rows; {frame.method.nunique()} methods; complete keys and matching counts')
    if args.command=='preview':
        from dashboard import render_results
        print('[saved]',render_results(args.results,args.output).resolve())

if __name__=='__main__':main()
