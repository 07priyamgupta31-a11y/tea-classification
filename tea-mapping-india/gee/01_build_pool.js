// ============================================================
// 01: BUILD THE TRAINING POOL. One row per sample point per year, 53 candidate features.
// (This is the pool-building part of the original "slim test script"; export_pool mode.)
// Output columns: class (1 = tea), region, year, poly_id, block (~5 km), uid, 53 features, NDVI_nobs.
// Tip: build 2023 first (tea_pool_v3), then 2021-2022 under another name and merge in 00_export_pool_csv.js.
// ============================================================

// ---------- SETTINGS ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var REGIONS = {
  dibrugarh:  ROOT + 'dibrugarh',       // 'tea' property true/false
  darjeeling: ROOT + 'darjeeling_v3',
  nilgiris:   ROOT + 'nilgiris'
};
var YEARS = [2023];
var POOL_ASSET = ROOT + 'tea_pool_v3';  // must not exist yet
var POINTS_PER_POLY = 30;
var BLOCK_DEG = 0.05;                   // ~5.5 km blocks
var N_HARM = 2;
var HARM_BANDS = ['NDVI', 'VH', 'VV'];
var USE_CANOPY = true;

var REGION_NAMES = Object.keys(REGIONS);
var LABELS = {};
REGION_NAMES.forEach(function (r) {
  LABELS[r] = ee.FeatureCollection(REGIONS[r]).filter(ee.Filter.notNull(['tea']))
    .map(function (f) { return f.set('class', ee.Number(ee.Algorithms.If(f.get('tea'), 1, 0))); });
  print(r + ' | polygons by class (0 non-tea, 1 tea)', LABELS[r].aggregate_histogram('class'));
});

// ---------- FEATURES (53 candidate features) ----------
function addS2Indices(img) {
  var s = img.divide(10000);
  var ndvi = s.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndmi = s.normalizedDifference(['B8', 'B11']).rename('NDMI');
  var ndre = s.normalizedDifference(['B8', 'B5']).rename('NDRE');
  var evi = s.expression('2.5 * (N - R) / (N + 6 * R - 7.5 * B + 1)',
    {N: s.select('B8'), R: s.select('B4'), B: s.select('B2')}).rename('EVI');
  return s.addBands([ndvi, ndmi, ndre, evi]).copyProperties(img, ['system:time_start']);
}

function harmonicFeatures(col, band, start) {
  var p = 'H_' + band;
  var x = ['c'];
  for (var k = 1; k <= N_HARM; k++) { x.push('cos' + k, 'sin' + k); }
  var withT = col.select(band).map(function (img) {
    var w = ee.Number(img.date().difference(start, 'year')).multiply(2 * Math.PI);
    var out = img.addBands(ee.Image.constant(1).rename('c'));
    for (var j = 1; j <= N_HARM; j++) {
      out = out.addBands(ee.Image.constant(w.multiply(j).cos()).rename('cos' + j))
               .addBands(ee.Image.constant(w.multiply(j).sin()).rename('sin' + j));
    }
    return out.toFloat();
  });
  var fit = withT.select(x.concat([band]))
    .reduce(ee.Reducer.linearRegression({numX: x.length, numY: 1}));
  var cn = [p + '_c'];
  for (var m = 1; m <= N_HARM; m++) { cn.push(p + '_a' + m, p + '_b' + m); }
  var coef = fit.select('coefficients').arrayProject([0]).arrayFlatten([cn]);
  var amp1 = coef.select(p + '_a1').hypot(coef.select(p + '_b1')).rename(p + '_amp1');
  var rmse = fit.select('residuals').arrayProject([0]).arrayFlatten([[p + '_rmse']]);
  return coef.addBands([amp1, rmse]);
}

function buildFeatures(aoi, year) {
  var start = ee.Date.fromYMD(year, 1, 1);
  var end = start.advance(1, 'year');
  var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi).filterDate(start, end)
    .linkCollection(csPlus, ['cs_cdf'])
    .map(function (img) {
      var mask = img.select('cs_cdf').gte(0.6);
      return addS2Indices(img.select(['B2','B3','B4','B5','B8','B11','B12']).updateMask(mask));
    });
  var med = s2.select(['B2','B3','B4','B5','B8','B11','B12','NDVI','NDMI','NDRE','EVI']).median();
  var ndviStats = s2.select('NDVI').reduce(
    ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), null, true));
  var amplitude = ndviStats.select('NDVI_p90').subtract(ndviStats.select('NDVI_p10')).rename('NDVI_amp');
  var bimonthly = [];
  for (var m = 1; m <= 11; m += 2) {
    bimonthly.push(s2.filterDate(ee.Date.fromYMD(year, m, 1), ee.Date.fromYMD(year, m, 1).advance(2, 'month'))
      .select('NDVI').median().unmask(ndviStats.select('NDVI_p50')).rename('NDVI_m' + m));
  }
  var glcm = med.select('B8').multiply(10000).toInt32().glcmTexture({size: 2})
    .select(['B8_contrast', 'B8_ent', 'B8_idm', 'B8_var']);
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi).filterDate(start, end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH']);
  var s1med = s1.median().rename(['VV_med', 'VH_med']);
  var s1std = s1.reduce(ee.Reducer.stdDev()).rename(['VV_std', 'VH_std']);
  var s1ratio = s1med.select('VH_med').subtract(s1med.select('VV_med')).rename('VH_VV');
  var parts = [med, ndviStats, amplitude].concat(bimonthly).concat([glcm, s1med, s1std, s1ratio]);
  if (USE_CANOPY) {
    parts.push(ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').rename('canopy_h'));
  }
  var src = {NDVI: s2, VH: s1, VV: s1};
  HARM_BANDS.forEach(function (b) { parts.push(harmonicFeatures(src[b], b, start)); });
  return ee.Image.cat(parts).toFloat();
}

// ---------- POINT TABLE ----------
function samplePoints(fc) {
  return fc.map(function (f) {
    var pts = ee.FeatureCollection.randomPoints(f.geometry(), POINTS_PER_POLY, 42);   // same seed every year
    var c = f.geometry().centroid(1).coordinates();
    var blk = ee.Number(c.get(0)).divide(BLOCK_DEG).floor().format('%d')
      .cat('_').cat(ee.Number(c.get(1)).divide(BLOCK_DEG).floor().format('%d'));
    return pts.map(function (p) {
      return p.set('class', f.get('class')).set('poly_id', f.id()).set('block', blk);
    });
  }).flatten();
}

var pool = null;
REGION_NAMES.forEach(function (r) {
  var pts = samplePoints(LABELS[r]);
  var aoi = LABELS[r].geometry().bounds();
  YEARS.forEach(function (y) {
    var rows = buildFeatures(aoi, y).sampleRegions({
      collection: pts, properties: ['class', 'poly_id', 'block'], scale: 10, tileScale: 4
    }).map(function (f) {
      return f.set('region', r).set('year', y)
              .set('uid', ee.String(r).cat('_').cat(ee.String(f.get('poly_id'))));
    });
    pool = pool ? pool.merge(rows) : rows;
  });
});
Export.table.toAsset({collection: pool, description: 'tea_pool', assetId: POOL_ASSET});
print('Tasks tab > tea_pool > Run. Points on masked pixels are dropped, so a few polygons lose points.');
