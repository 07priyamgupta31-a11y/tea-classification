// ============================================================
// Train on the tea pool, test on hard-negative polygons (no tea class).
// ALL hard-negative polygons are treated as NON-TEA. The only thing measured is
// how often the model wrongly calls them tea (false-tea rate). Tea recall cannot
// be measured from these polygons.
// Run in GEE; if the Console times out, set PRINT_SUMMARY = false and use the CSV.
// ============================================================

// ---------- SETTINGS (check these) ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var HARD_NEG = ROOT + 'hard_neg';          // <- your 53-polygon asset; needs an 'id' property
var POOL = ROOT + 'tea_pool_v3';           // training pool; use your all-years pool asset to train on 3 years
var TEST_YEAR = 2023;                      // year the hard-negative features are computed for
var PRINT_SUMMARY = true;

var POINTS_PER_POLY = 30;
var N_TREES = 200;
var THRESHOLD = 0.5;
var CONTROL_N = 10;                        // known tea polygons (in training!) to check the feature pipeline; 0 = skip

var SELECTED_20 = ['B8_var','B2','B5','H_VV_c','B12','NDVI_m9','B8_contrast','canopy_h','B11','H_NDVI_b1',
                   'NDVI_p90','B3','VV_med','NDVI_m1','B8','NDVI_m11','H_NDVI_a1','H_VH_c','H_NDVI_b2','H_NDVI_amp1'];
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year', 'poly_id', 'uid', 'NDVI_nobs'];

// harmonic settings must match how the pool was built
var N_HARM = 2;
var HARM_BANDS = ['NDVI', 'VH', 'VV'];
var USE_CANOPY = true;

// ---------- TRAINING ----------
var pool = ee.FeatureCollection(POOL);
var ALL_FEATURES = pool.first().propertyNames().removeAll(NOT_FEATURES).sort();
print('features in pool (expected 53)', ALL_FEATURES.size());
var train = pool.filter(ee.Filter.notNull(ALL_FEATURES));
print('training rows', train.size());

function rf(features) {
  return ee.Classifier.smileRandomForest({numberOfTrees: N_TREES, seed: 42})
    .setOutputMode('PROBABILITY')
    .train({features: train, classProperty: 'class', inputProperties: features});
}
var clf20 = rf(SELECTED_20);
var clf53 = rf(ALL_FEATURES);

// ---------- TEST POLYGONS ----------
var hn = ee.FeatureCollection(HARD_NEG).map(function (f) {
  return f.set('hn_id', f.get('id')).set('group', 'hard_negative');
});
print('hard-negative polygons (expected 53)', hn.size());

// do any hard-negative polygons overlap polygons used for training?
var labels = ee.FeatureCollection(ROOT + 'dibrugarh')
  .merge(ee.FeatureCollection(ROOT + 'darjeeling_v3'))
  .merge(ee.FeatureCollection(ROOT + 'nilgiris'));
var overlap = hn.map(function (f) {
  return f.set('n_overlap', labels.filterBounds(f.geometry()).size());
}).filter(ee.Filter.gt('n_overlap', 0));
print('hard-negative polygons that overlap training polygons (should be 0)', overlap.size());
print('their ids', overlap.aggregate_array('id'));

var test = hn;
if (CONTROL_N > 0) {
  var control = ee.FeatureCollection(ROOT + 'dibrugarh').filter(ee.Filter.eq('tea', true))
    .limit(CONTROL_N).map(function (f) {
      return f.set('hn_id', f.get('id')).set('group', 'control_tea');
    });
  test = hn.merge(control);
}

// ---------- FEATURES (same code as the slim script) ----------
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

// ---------- SAMPLE POINTS ----------
// split polygons into 1-degree cells so each feature stack only covers a small area
test = test.map(function (f) {
  var c = f.geometry().centroid(1).coordinates();
  var cell = ee.Number(c.get(0)).floor().format('%d').cat('_').cat(ee.Number(c.get(1)).floor().format('%d'));
  return f.set('cell', cell);
});
var cells = test.aggregate_array('cell').distinct().getInfo();
print('1-degree cells to process', cells);

var rows = null;
cells.forEach(function (cell) {
  var polys = test.filter(ee.Filter.eq('cell', cell));
  var pts = polys.map(function (f) {
    return ee.FeatureCollection.randomPoints(f.geometry(), POINTS_PER_POLY, 42)
      .map(function (p) {
        return p.set('hn_id', f.get('hn_id')).set('group', f.get('group')).set('cell', cell);
      });
  }).flatten();
  var sampled = buildFeatures(polys.geometry().bounds(), TEST_YEAR).sampleRegions({
    collection: pts, properties: ['hn_id', 'group', 'cell'], scale: 10, tileScale: 4
  });
  rows = rows ? rows.merge(sampled) : sampled;
});

// ---------- CLASSIFY ----------
var scored = rows.classify(clf20, 'p20').classify(clf53, 'p53').map(function (f) {
  return f.set('tea20', ee.Number(f.get('p20')).gte(THRESHOLD),
               'tea53', ee.Number(f.get('p53')).gte(THRESHOLD));
});

Export.table.toDrive({
  collection: scored, description: 'hard_negative_points', fileFormat: 'CSV',
  selectors: ['group', 'hn_id', 'cell', 'p20', 'p53', 'tea20', 'tea53']
});
print('Export defined: Tasks tab > hard_negative_points > Run, then upload the CSV.');

// ---------- SUMMARY ----------
if (PRINT_SUMMARY) {
  function share(fc, prop) { return ee.Number(fc.filter(ee.Filter.eq(prop, 1)).size()).divide(fc.size()); }
  var hnPts = scored.filter(ee.Filter.eq('group', 'hard_negative'));
  var asNum = hnPts.map(function (f) {
    return f.set('tea20', ee.Number(f.get('p20')).gte(THRESHOLD).int(),
                 'tea53', ee.Number(f.get('p53')).gte(THRESHOLD).int());
  });
  print('hard-negative points kept (requested: polygons x ' + POINTS_PER_POLY + ')', asNum.size());
  print('share of hard-negative points called TEA, 20 features', share(asNum, 'tea20'));
  print('share of hard-negative points called TEA, 53 features', share(asNum, 'tea53'));

  var perPoly = hn.map(function (f) {
    var pts = asNum.filter(ee.Filter.eq('hn_id', f.get('hn_id')));
    return ee.Feature(null, {
      id: f.get('hn_id'), points: pts.size(),
      mean_p20: pts.aggregate_mean('p20'), share_tea20: pts.aggregate_mean('tea20'),
      mean_p53: pts.aggregate_mean('p53'), share_tea53: pts.aggregate_mean('tea53')
    });
  }).sort('share_tea20', false);
  print('per polygon, worst first (share_tea = share of its points called tea)', perPoly);

  if (CONTROL_N > 0) {
    var ctrl = scored.filter(ee.Filter.eq('group', 'control_tea')).map(function (f) {
      return f.set('tea20', ee.Number(f.get('p20')).gte(THRESHOLD).int());
    });
    print('CONTROL (known tea, in training, so optimistic): share called tea, 20 features', share(ctrl, 'tea20'));
  }
}
