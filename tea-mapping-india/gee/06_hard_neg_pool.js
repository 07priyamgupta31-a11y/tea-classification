// ============================================================
// Step 1 of 2: build a feature pool for the hard-negative polygons (random non-tea + coffee),
// in the same format as tea_pool_v3, and export it as an asset.
// Every polygon here is labelled NON-TEA (class 0).
// ============================================================

// ---------- SETTINGS ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var HARD_NEG = ROOT + 'hard_neg';                 // polygon asset: the 71 hard negatives, or reviewed mined candidates
var ID_FIELD = 'id';                              // 'id' for hard_neg, 'cand_id' for mined candidates
var VERDICT_FILTER = null;                        // null = use all; 'nontea' = only reviewed non-tea candidates
var OUT_ASSET = ROOT + 'hard_neg_pool';           // must not exist yet (mined candidates: ROOT + 'mined_pool')
var YEAR = 2023;
var POINTS_PER_POLY = 30;
var BLOCK_DEG = 0.05;                             // same ~5 km block rule as the slim script

var N_HARM = 2;
var HARM_BANDS = ['NDVI', 'VH', 'VV'];
var USE_CANOPY = true;

var hnRaw = ee.FeatureCollection(HARD_NEG);
if (VERDICT_FILTER) { hnRaw = hnRaw.filter(ee.Filter.eq('verdict', VERDICT_FILTER)); }
var hn = hnRaw.map(function (f) {
  var c = f.geometry().centroid(1).coordinates();
  var cell = ee.Number(c.get(0)).floor().format('%d').cat('_').cat(ee.Number(c.get(1)).floor().format('%d'));
  var blk = ee.Number(c.get(0)).divide(BLOCK_DEG).floor().format('%d')
    .cat('_').cat(ee.Number(c.get(1)).divide(BLOCK_DEG).floor().format('%d'));
  return f.set('cell', cell, 'block', blk);
});
print('hard-negative polygons', hn.size());
print('polygons per 1-degree cell', hn.aggregate_histogram('cell'));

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

// ---------- SAMPLE POINTS AND EXPORT ----------
var cells = hn.aggregate_array('cell').distinct().getInfo();
var rows = null;
cells.forEach(function (cell) {
  var polys = hn.filter(ee.Filter.eq('cell', cell));
  var pts = polys.map(function (f) {
    return ee.FeatureCollection.randomPoints(f.geometry(), POINTS_PER_POLY, 42).map(function (p) {
      return p.set('poly_id', ee.String(ee.Algorithms.String(f.get(ID_FIELD))))
              .set('block', f.get('block')).set('cell', cell)
              .set('zone', ee.Algorithms.If(f.propertyNames().contains('zone'), f.get('zone'), 'hardneg'));
    });
  }).flatten();
  var sampled = buildFeatures(polys.geometry().bounds(), YEAR).sampleRegions({
    collection: pts, properties: ['poly_id', 'block', 'cell', 'zone'], scale: 10, tileScale: 4
  }).map(function (f) {
    return f.set('class', 0, 'region', 'hardneg', 'year', YEAR,
                 'uid', ee.String('hardneg_').cat(ee.String(f.get('poly_id'))));
  });
  rows = rows ? rows.merge(sampled) : sampled;
});
print('rows kept (requested: polygons x ' + POINTS_PER_POLY + ')', rows.size());
Export.table.toAsset({collection: rows, description: 'hard_neg_pool', assetId: OUT_ASSET});
print('Tasks tab > hard_neg_pool > Run. When it finishes, run all_datasets_polygon_test.js');
