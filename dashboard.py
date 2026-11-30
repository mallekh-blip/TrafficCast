"""TrafficCast verified 100-sensor historical replay and aggregate results preview."""
from pathlib import Path
from html import escape
from evaluate import verify_results

def render_results(source, destination):
    frame=verify_results(source)
    blocks=[]
    for subset, group in frame.groupby('subset'):
        table=group.pivot(index='method',columns='horizon',values='RMSE')
        blocks.append('<h2>'+escape(subset)+'</h2>'+table.round(3).to_html())
    html='<!doctype html><meta charset="utf-8"><title>TrafficCast results preview</title><style>body{font:17px system-ui;background:#f5f7fb;color:#17304d;max-width:1000px;margin:48px auto;padding:24px}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;text-align:right;border-bottom:1px solid #dde4ef}h1{color:#07316c}</style><h1>TrafficCast · Results preview</h1><p>100 sensors · seed 42 · 2019 test. RMSE: vehicles per five-minute interval. Lower is better.</p><p>Holiday-unaffected results use the project\'s broader exclusion rule. This preview contains aggregate results, not live forecasts or SHAP explanations.</p>'+''.join(blocks)
    path=Path(destination)
    if path.exists(): raise FileExistsError(path)
    path.write_text(html,encoding='utf-8')
    return path


"""TrafficCast historical replay. Run from any directory; no training required."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('TC_MAP_DATA', ROOT / 'dashboard_data'))
VALUES = ['actual', 'pred', 'persistence', 'last_week']

def load_data(folder):
    import json
    import hashlib
    folder = Path(folder)
    manifest = json.loads((folder / 'dashboard_manifest.json').read_text())
    if (manifest.get('status'), manifest.get('n_sensors'), manifest.get('seed'), manifest.get('model')) != ('complete',100,42,'LightGBM B'):
        raise ValueError('Expected verified 100-sensor LightGBM B dashboard export. Run export-dashboard first.')
    required = {'dashboard_predictions.csv.gz','dashboard_sensors.csv','dashboard_coverage.csv',
                'reproduction_checks.csv','multiyear_results.csv','multiyear_quarters.csv','comparison.csv'}
    if not required <= set(manifest.get('files', {})):
        raise ValueError('Dashboard manifest is incomplete')
    for name in required:
        digest = hashlib.sha256()
        with (folder / name).open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != manifest['files'][name]:
            raise ValueError(f'Dashboard file changed: {name}')
    d = pd.read_csv(folder / 'dashboard_predictions.csv.gz', parse_dates=['time'], dtype={'sensor_id': str})
    s = pd.read_csv(folder / 'dashboard_sensors.csv', dtype={'sensor_id': str})
    if len(s) != 100 or set(s.sensor_id) != set(manifest['sensor_ids']):
        raise ValueError('Dashboard sensor set differs from the verified 100-sensor selection')
    if len(d) != manifest['snapshot_rows']:
        raise ValueError('Snapshot count differs from manifest')
    if s.sensor_id.duplicated().any() or d.duplicated(['time', 'sensor_id', 'horizon']).any():
        raise ValueError('Duplicate sensor metadata or forecast keys.')
    if set(d.sensor_id) != set(s.sensor_id) or set(d.horizon) != {15, 30, 60}:
        raise ValueError('Sensor IDs or forecast horizons do not match the expected inputs.')
    if not np.isfinite(d[VALUES].to_numpy()).all() or not np.isfinite(s[['lat', 'lng']].to_numpy()).all():
        raise ValueError('Missing/non-finite forecast values or coordinates.')
    if not s.lat.between(-90,90).all() or not s.lng.between(-180,180).all():
        raise ValueError('Invalid sensor coordinates.')
    if not (d.time.dt.year.eq(2019) & d.time.dt.minute.eq(0) & d.time.dt.second.eq(0)).all():
        raise ValueError('Expected hourly forecast origins in 2019.')
    return d, s

def cell_frame(snapshot, sensors):
    """Keep every selected cell, including cells with no retained rows."""
    base = sensors.groupby('cell').agg(selected=('sensor_id','size'), sensor_ids=('sensor_id', lambda x: ', '.join(x)))
    joined = snapshot.merge(sensors[['sensor_id','cell']], on='sensor_id', validate='many_to_one')
    means = joined.groupby('cell')[VALUES].mean()
    counts = joined.groupby('cell').size().rename('available')
    out = base.join(means).join(counts)
    out['available'] = out.available.fillna(0).astype(int)
    out['error'] = out.pred - out.actual
    return out.reset_index()

def cell_error_limit(predictions, sensors):
    rows = predictions[['time', 'horizon', 'sensor_id', 'pred', 'actual']].merge(
        sensors[['sensor_id', 'cell']], on='sensor_id', validate='many_to_one'
    )
    rows['error'] = rows.pred - rows.actual
    cell_errors = rows.groupby(['time', 'horizon', 'cell'])['error'].mean()
    # An all-zero percentile still needs a nonzero span to render the scale.
    return float(cell_errors.abs().quantile(0.99)) or 1.0

def daily_series(d, sensor_ids, day, horizon):
    start = pd.Timestamp(day).normalize()
    sub = d[d.sensor_id.isin(sensor_ids) & d.horizon.eq(horizon) & d.time.ge(start) & d.time.lt(start+pd.Timedelta(days=1))]
    means = sub.groupby('time')[VALUES].mean()
    means['available'] = sub.groupby('time').size()
    return means.reindex(pd.date_range(start, periods=24, freq='h'))

def load_shap(folder, shap_folder=None):
    """Accept only explanations bound to this exact dashboard and saved models."""
    import json
    from data import sha256
    from features import feature_names
    folder = Path(folder)
    root = Path(shap_folder) if shap_folder is not None else folder/'shap'
    if not root.exists():
        return None
    manifest = json.loads((root/'shap_manifest.json').read_text())
    dm = json.loads((folder/'dashboard_manifest.json').read_text())
    if (manifest.get('status'),manifest.get('model'),manifest.get('n_sensors'),manifest.get('sample_rows'),manifest.get('rows_per_sensor')) != ('complete','LightGBM B',100,3000,30):
        raise ValueError('Unexpected SHAP sample manifest')
    if manifest['dashboard_manifest_sha256'] != sha256(folder/'dashboard_manifest.json'):
        raise ValueError('SHAP belongs to a different dashboard export')
    if set(manifest['sensor_ids']) != set(dm['sensor_ids']):
        raise ValueError('SHAP sensor set differs')
    for h in (15,30,60):
        name = f'lgb_B_h{h}.txt'
        if manifest['model_hashes'][name] != dm['model_hashes'][name]:
            raise ValueError('SHAP saved-model hash differs')
    for name in ('shap_examples.csv.gz','shap_values.csv.gz','shap_summary.csv'):
        if sha256(root/name) != manifest['files'][name]:
            raise ValueError(f'SHAP file changed: {name}')
    rows = pd.read_csv(root/'shap_examples.csv.gz',dtype={'sensor_id':str,'sample_id':str},parse_dates=['time'])
    values = pd.read_csv(root/'shap_values.csv.gz',dtype={'sample_id':str})
    summary = pd.read_csv(root/'shap_summary.csv')
    keys=['sample_id','horizon']
    if len(rows)!=9000 or rows.duplicated(keys).any() or values.duplicated(keys+['feature']).any():
        raise ValueError('Invalid SHAP row keys')
    if not np.isfinite(rows[['actual','prediction','base_value']].to_numpy()).all() or not np.isfinite(values[['shap_value','feature_value']].to_numpy()).all():
        raise ValueError('Non-finite SHAP values')
    shared = None
    for h in (15,30,60):
        part=rows[rows.horizon.eq(h)]
        if len(part)!=3000 or set(part.sensor_id)!=set(dm['sensor_ids']) or not part.groupby('sensor_id').size().eq(30).all():
            raise ValueError('SHAP requires 30 examples from each of the 100 sensors')
        if part.duplicated(['sensor_id','time']).any() or not part.time.dt.year.eq(2019).all():
            raise ValueError('Invalid SHAP example timestamps')
        identity=set(map(tuple,part[['sample_id','sensor_id','time']].to_numpy()))
        if shared is not None and identity != shared:
            raise ValueError('SHAP horizons must explain the same sample rows')
        shared=identity
        v=values[values.horizon.eq(h)]
        if set(v.feature)!=set(feature_names(h,'B')) or len(v)!=3000*12 or not v.groupby('sample_id').size().eq(12).all():
            raise ValueError('Incomplete SHAP feature contributions')
    sums=values.groupby(keys,as_index=False).shap_value.sum()
    joined=rows.merge(sums,on=keys,how='outer',indicator=True,validate='one_to_one')
    if not joined['_merge'].eq('both').all() or not np.allclose(joined.base_value+joined.shap_value,joined.prediction,rtol=0,atol=1e-5):
        raise ValueError('SHAP contributions do not reconstruct predictions')
    calculated=values.assign(magnitude=values.shap_value.abs()).groupby(['horizon','feature'],as_index=False).agg(mean_abs_shap=('magnitude','mean'),mean_shap=('shap_value','mean'))
    check=summary.merge(calculated,on=['horizon','feature'],how='outer',indicator=True,suffixes=('_saved','_computed'),validate='one_to_one')
    if not check['_merge'].eq('both').all() or not np.allclose(check.mean_abs_shap_saved,check.mean_abs_shap_computed,rtol=0,atol=1e-8) or not np.allclose(check.mean_shap_saved,check.mean_shap_computed,rtol=0,atol=1e-8):
        raise ValueError('SHAP summary differs from example contributions')
    return rows,values,summary,manifest


def feature_label(name):
    labels={'flow_now':'Current flow','flow_lag_15':'Flow 15 minutes ago','flow_lag_30':'Flow 30 minutes ago',
        'flow_lag_60':'Flow 60 minutes ago','flow_mean_60':'Previous 60-minute mean','hour':'Time of day',
        'dow':'Day of week','is_weekend':'Weekend indicator','is_holiday':'Federal holiday indicator','lanes':'Lane count'}
    if name.startswith('daily_'): return 'Same target time yesterday'
    if name.startswith('seasonal_'): return 'Same target time last week'
    return labels.get(name,name)


def explanation_figures(shap_data, horizon, example_id):
    import plotly.graph_objects as go
    rows,values,summary,manifest=shap_data
    ranked=summary[summary.horizon.eq(horizon)].sort_values('mean_abs_shap')
    overall=go.Figure(go.Bar(x=ranked.mean_abs_shap,y=[feature_label(f) for f in ranked.feature],orientation='h',marker_color='#009c95'))
    overall.update_layout(template='plotly_white',height=470,margin={'l':210,'r':25,'t':45,'b':60},
        title=f'Feature influence across the explanation sample · {horizon} min',
        xaxis_title='Mean absolute SHAP contribution (vehicles / 5 min)',yaxis_title=None)
    row=rows[rows.horizon.eq(horizon)&rows.sample_id.eq(example_id)]
    if len(row)!=1:
        raise ValueError('Select a valid SHAP example')
    row=row.iloc[0]
    local=values[values.horizon.eq(horizon)&values.sample_id.eq(example_id)].copy()
    local=local.iloc[np.argsort(local.shap_value.abs().to_numpy())[::-1]]
    labels=['Model baseline']+[feature_label(f) for f in local.feature]+['Prediction']
    waterfall=go.Figure(go.Waterfall(orientation='h',y=labels,
        measure=['absolute']+['relative']*len(local)+['total'],
        x=[row.base_value]+local.shap_value.tolist()+[0],
        increasing={'marker':{'color':'#009c95'}},decreasing={'marker':{'color':'#d76e51'}},
        totals={'marker':{'color':'#142f49'}},connector={'line':{'color':'#aab8c5'}}))
    waterfall.update_layout(template='plotly_white',height=560,margin={'l':210,'r':25,'t':45,'b':60},
        title='How the model formed this prediction',xaxis_title='Vehicles / 5 min',showlegend=False,yaxis={'autorange':'reversed'})
    target=row.time+pd.Timedelta(minutes=horizon)
    description=(f'Sensor {row.sensor_id} | origin {row.time} | target {target}. '
        f'Prediction {row.prediction:.2f}; observed {row.actual:.2f}. '
        f'Model baseline {row.base_value:.2f} + signed contributions {local.shap_value.sum():.2f} = {row.prediction:.2f}. '
        'This model baseline is the TreeSHAP expected value, not the Persistence forecast.')
    detail=local[['feature','feature_value','shap_value']].copy()
    detail['feature']=detail.feature.map(feature_label)
    return overall,waterfall,description,detail.round(4).to_dict('records')


def build_app(folder=DATA):
    import h3
    import plotly.graph_objects as go
    from dash import Dash, dcc, html, Input, Output, dash_table
    from dash.dash_table.Format import Format, Scheme
    folder = Path(folder)
    d, s = load_data(folder)
    shap_data = load_shap(folder)
    to_cell = getattr(h3, 'latlng_to_cell', None) or h3.geo_to_h3
    boundary = getattr(h3, 'cell_to_boundary', None) or h3.h3_to_geo_boundary
    s['cell'] = [to_cell(lat, lng, 7) for lat,lng in zip(s.lat,s.lng)]
    features=[]
    for cell in sorted(s.cell.unique()):
        ring=[[lng,lat] for lat,lng in boundary(cell)]; ring.append(ring[0])
        features.append({'type':'Feature','id':cell,'properties':{},'geometry':{'type':'Polygon','coordinates':[ring]}})
    geo={'type':'FeatureCollection','features':features}
    max_flow=float(d[['actual','pred']].to_numpy().max())
    max_error = cell_error_limit(d, s)
    coverage=pd.read_csv(folder/'dashboard_coverage.csv', dtype={'sensor_id':str})
    table=s.merge(coverage[['sensor_id','coverage_pct']],on='sensor_id',how='left',validate='one_to_one').drop(columns='cell')
    table=table.rename(columns={'coverage_pct':'Evaluation coverage (%)'})
    results=verify_results(folder/'comparison.csv')
    method_order = ['Persistence', 'Same time last week', 'SES', 'LightGBM A',
                    'LightGBM B', 'XGBoost A', 'XGBoost B']
    summary = results[results.subset.eq('all days')].pivot(
        index='method', columns='horizon', values='RMSE'
    ).reindex(method_order).reset_index()
    summary.columns=[str(c) for c in summary.columns]
    summary_columns = [{'name': 'Method', 'id': 'method'}] + [
        {'name': f'{h} min', 'id': h, 'type': 'numeric',
         'format': Format(precision=3, scheme=Scheme.fixed)}
        for h in ('15', '30', '60')
    ]
    table=table.round(3)
    app=Dash(__name__)
    app.title='TrafficCast | 100-sensor historical replay'
    app.index_string = '''<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>body{margin:0;background:#f3f6fa;color:#17324d;font-family:Arial,sans-serif}
h1{font-size:32px;letter-spacing:-1px;margin:0 0 12px}h2,h3{color:#153652}
.section{background:#fff;border:1px solid #e0e7ee;border-radius:14px;padding:22px;margin:20px 0;box-shadow:0 4px 16px #18304706}
.hero{background:#112c46;color:#fff;border-radius:16px;padding:28px;margin-bottom:24px}
.hero p{color:#c9dce9;line-height:1.6}.badge{display:inline-block;padding:7px 12px;border:1px solid #547086;border-radius:20px;margin-right:8px;font-size:13px}
p{line-height:1.6}label{font-weight:600}button{cursor:pointer}.js-plotly-plot{border-radius:10px;overflow:hidden}
@media(max-width:700px){h1{font-size:25px}.section{padding:12px}.hero{padding:20px}}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>'''

    if shap_data is None:
        shap_panel=html.Div([html.H2('Why did the model predict this flow?'),
            html.P('SHAP has not been exported for these saved models yet. Run the export-shap command, then restart the dashboard.')],className='section')
    else:
        examples=shap_data[0][shap_data[0].horizon.eq(15)].sort_values(['sensor_id','time'])
        shap_panel=html.Div([html.H2('Why did the model predict this flow?'),
            html.P('LightGBM B · native TreeSHAP · 3,000 retained 2019 examples: 30 per sensor, sampling seed 2026. The same examples are explained at each horizon.'),
            html.P('This section uses its own controls. It does not follow the map date, hour or selected sensor. The sample gives each sensor equal weight; it is not the full-test distribution.'),
            html.Label('Explanation horizon (minutes)'),dcc.RadioItems(id='shap-horizon',options=[15,30,60],value=60,inline=True),
            dcc.Graph(id='shap-global'),
            html.Label('Choose a sampled forecast (search by sensor ID or date)'),
            dcc.Dropdown(id='shap-example',options=[{'label':f'{r.sensor_id} | {r.time}','value':r.sample_id} for r in examples.itertuples()],value=examples.iloc[0].sample_id,clearable=False),
            html.P(id='shap-description'),dcc.Graph(id='shap-local'),
            html.Details([html.Summary('Feature values and signed contributions'),
                dash_table.DataTable(id='shap-details',columns=[{'name':label,'id':key} for key,label in [('feature','Feature'),('feature_value','Input value'),('shap_value','SHAP contribution')]],style_cell={'padding':'10px','textAlign':'left'},style_table={'overflowX':'auto'})]),
            html.P('Larger absolute SHAP values indicate greater influence on predictions in this sample, not better accuracy. Positive contributions raise the prediction relative to the model baseline; negative contributions lower it. Correlated lag features can share attribution. These explanations describe the model, not causal effects on traffic.')],className='section')

    app.layout=html.Div(style={'fontFamily':'Arial,sans-serif','maxWidth':'1250px','margin':'24px auto','padding':'16px','color':'#183047'},children=[
        html.Div([html.H1('TrafficCast'),html.P('Short-term freeway traffic flow • 2019 historical replay'),
                  html.Span('100 audited sensors',className='badge'),html.Span('LightGBM B',className='badge'),
                  html.Span('Seed 42',className='badge')],className='hero'),
        html.H2('Explore forecasts on the sensor map'),
        html.P('Flow is measured in vehicles per five-minute interval. Select a date, forecast horizon and origin hour.'),
        html.P('Hexagons summarize selected sensors, not all roads. Opposite travel directions may share a cell. Grey means no retained observation; it does not mean zero traffic.'),
        html.Div([dcc.DatePickerSingle(id='day',min_date_allowed='2019-01-01',max_date_allowed='2019-12-31',date='2019-06-03'),
                  html.Label(' Forecast horizon (minutes): '),dcc.RadioItems(id='horizon',options=[15,30,60],value=60,inline=True),
                  dcc.Dropdown(id='view',options=[{'label':v,'value':k} for k,v in [('pred','Predicted flow'),('actual','Observed flow'),('error','Prediction minus observation')]],value='pred',clearable=False)],style={'display':'grid','gap':'12px'}),
        html.P('Forecast origin hour (source clock; timezone interpretation remains undocumented):'),
        dcc.Slider(id='hour',min=0,max=23,step=1,value=16,marks={i:f'{i:02}:00' for i in range(0,24,3)},tooltip={'placement':'bottom','always_visible':True}),
        html.H3(id='counts'),html.P(id='target'),dcc.Graph(id='map', config={'displayModeBar': False}),
        html.Label('Daily comparison:'),dcc.Dropdown(id='selection',options=[{'label':'All selected sensors','value':'all'}]+[{'label':f"{r.sensor_id}  |  {r.fwy}  |  {r.direction}",'value':r.sensor_id} for r in s.itertuples()],value='all',clearable=False),
        dcc.Graph(id='series'),dcc.Graph(id='contributors'),
        html.P('The chart averages the same available sensors for all four methods at each origin. Contributors can change between hours; gaps remain gaps. These hourly snapshots are not hourly traffic totals and are not the full evaluation dataset.'),
        html.Div([html.H2('Verified 2019 evaluation'),
            html.P('RMSE on all retained five-minute test rows, not the hourly chart sample. Lower is better. Seven-method comparison on the 100-sensor evaluation. The interactive map and daily forecast chart use LightGBM B; the table also includes the separately evaluated SES and XGBoost models.'),
            dash_table.DataTable(data=summary.to_dict('records'),columns=summary_columns,
                style_cell={'padding':'12px','textAlign':'left'},style_header={'backgroundColor':'#e9f2f7','fontWeight':'bold'}),
            html.P('The model comparison uses the complete retained test rows. The SHAP section below uses a separate descriptive sample.')],className='section'),
        shap_panel,
        html.H3('Selected sensors and evaluation coverage'),
        html.P('Evaluation coverage uses retained five-minute rows / scheduled sensor-time pairs, including excluded dates. This measures data availability, not geographic road coverage.'),
        dash_table.DataTable(data=table.to_dict('records'),columns=[{'name':c,'id':c} for c in table.columns],page_size=10,sort_action='native',style_table={'overflowX':'auto'},style_cell={'textAlign':'left','padding':'8px'}),
        html.P('Retrospective complete-case replay: forecasts are shown only where the saved evaluation row exists. Missing rows do not establish that a live forecasting service would fail. Map background requires internet.')])

    @app.callback(Output('map','figure'),Output('counts','children'),Output('target','children'),Input('day','date'),Input('hour','value'),Input('horizon','value'),Input('view','value'))
    def update_map(day,hour,horizon,view):
        ts=pd.Timestamp(day or '2019-06-03').normalize()+pd.Timedelta(hours=hour)
        snap=d[d.time.eq(ts)&d.horizon.eq(horizon)]
        cells=cell_frame(snap,s)
        fig=go.Figure()
        missing = cells[cells.available.eq(0)]
        fig.add_trace(go.Choroplethmap(
            geojson=geo, locations=missing.cell, z=[0]*len(missing),
            colorscale=[[0, '#666e79'], [1, '#666e79']], showscale=False,
            marker_opacity=0.9, marker_line_width=1,
            customdata=missing[['selected', 'sensor_ids']],
            hovertemplate='No retained observations<br>Selected sensors: %{customdata[0]}'
                          '<br>IDs: %{customdata[1]}<extra></extra>'
        ))
        available=cells[cells.available.gt(0)]
        fig.add_trace(go.Choroplethmap(geojson=geo,locations=available.cell,z=available[view],zmin=-max_error if view=='error' else 0,zmax=max_error if view=='error' else max_flow,colorscale='RdBu_r' if view=='error' else 'Viridis',marker_opacity=.8,marker_line_width=1,colorbar={'title':'vehicles/5 min'},customdata=available[['available','selected','sensor_ids']],hovertemplate='Mean: %{z:.1f}<br>Available / selected: %{customdata[0]} / %{customdata[1]}<br>IDs: %{customdata[2]}<extra></extra>'))
        status=s.sensor_id.isin(snap.sensor_id)
        fig.add_trace(go.Scattermap(lat=s.lat,lon=s.lng,mode='markers',marker={'size':8,'color':np.where(status,'#11283f','#ffffff').tolist()},text=[f'{r.sensor_id} | {r.fwy} | {r.direction} | '+('retained row available' if ok else 'no retained row') for r,ok in zip(s.itertuples(),status)],hovertemplate='%{text}<extra>Selected sensor</extra>'))
        fig.update_layout(map={'style':'carto-positron','center':{'lat':float(s.lat.mean()),'lon':float(s.lng.mean())},'zoom':8.4},height=570,margin={'l':0,'r':0,'t':0,'b':0},showlegend=False,uirevision='keep-map')
        description = f'Origin: {ts}  →  target: {ts+pd.Timedelta(minutes=horizon)}.'
        if view == 'error':
            description += (
                f' Fixed error colour scale: ±{max_error:.1f} vehicles/5 min.'
                ' Limits use the 99th percentile of absolute hexagon averages across all replay dates and horizons.'
                ' Colours saturate at the limits. Hover for the original mean signed error, which can include cancellation.'
            )
        else:
            description += ' Fixed flow colour scale across dates.'
        return fig, f'{len(snap)} / {len(s)} selected sensors available  |  {len(available)} / {len(cells)} sampled hexagons available', description

    @app.callback(Output('series','figure'),Output('contributors','figure'),Input('day','date'),Input('horizon','value'),Input('selection','value'))
    def update_series(day,horizon,selection):
        ids=s.sensor_id.tolist() if selection=='all' else [selection]
        series=daily_series(d,ids,day or '2019-06-03',horizon)
        fig=go.Figure()
        for col,label in [('actual','Observed'),('pred','LightGBM B'),('persistence','Persistence'),('last_week','Same time last week')]:
            fig.add_trace(go.Scatter(x=series.index,y=series[col],name=label,mode='lines+markers',connectgaps=False,line={'color':{'actual':'#142f49','pred':'#009c95','persistence':'#e79831','last_week':'#8b6ac8'}[col]}))
        fig.update_layout(template='plotly_white',height=460,yaxis_title='Mean vehicles / 5 min',xaxis_title=f'Forecast origin; target = origin + {horizon} minutes',margin={'t':90,'b':85,'l':65,'r':20},legend={'orientation':'h','yanchor':'bottom','y':1.08,'xanchor':'left','x':0},xaxis={'title_standoff':18})
        count=go.Figure(go.Bar(x=series.index,y=series.available.fillna(0),name='Available sensors'))
        count.update_layout(template='plotly_white',height=190,yaxis={'title':'Sensors','range':[0,len(ids)+1]},margin={'t':10,'b':40},showlegend=False)
        return fig,count
    if shap_data is not None:
        @app.callback(Output('shap-global','figure'),Output('shap-local','figure'),
                      Output('shap-description','children'),Output('shap-details','data'),
                      Input('shap-horizon','value'),Input('shap-example','value'))
        def update_explanations(horizon, example_id):
            return explanation_figures(shap_data,horizon,example_id)
    return app

if __name__=='__main__':
    print(f'[load] {DATA}')
    app=build_app()
    print('[ready] Open http://127.0.0.1:8050 (Ctrl+C to stop)')
    app.run(host='127.0.0.1',port=int(os.environ.get('TC_MAP_PORT','8050')),debug=False)



