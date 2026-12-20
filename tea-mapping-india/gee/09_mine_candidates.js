// ============================================================
// 09: HARD-NEGATIVE MINING, step 1. Find places where the classifier calls land tea
// that is NOT inside any labelled polygon, and export the worst of them for HUMAN REVIEW.
//   mode 'no_tea'    : zones believed to contain no tea (e.g. Punjab foothills). High-probability
//                      points there are almost certainly false positives, but still glance at them.
//   mode 'in_region' : around the three labelled regions. High-probability points here are often
//                      real, unlabelled tea, so every candidate MUST be reviewed before use.
// The model is trained WITHOUT the TEST_CELLS hard negatives, so those stay a clean test.
// Then: python -m tea_mapping.mining make-review <the exported CSVs>
// ============================================================

// ---------- SETTINGS ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var POOL_TEA = ROOT + 'tea_pool_v3';
var POOL_HN = ROOT + 'hard_neg_pool';
var LULC = 'projects/corestack-datasets/assets/datasets/lulc_v4/pan_india/lulc_v4_2023_2024';
var YEAR = 2023;

// from results/problem_areas_by_cell.csv (python -m tea_mapping.gee_outputs problem-areas ...)
var MINE_CELLS = ['74_33', '85_21', '76_31', '75_30'];   // classifier clearly wrong here; CONFIRM no tea grows in them
var TEST_CELLS = ['88_21', '86_21', '77_29', '75_31', '75_33', '78_30', '77_30', '75_12', '76_32', '79_24', '74_29', '89_21'];
var IN_REGION = {dibrugarh: ROOT + 'dibrugarh', darjeeling: ROOT + 'darjeeling_v3', nilgiris: ROOT + 'nilgiris'};
var BUFFER_M = 10000;      // look this far around each labelled region
var N_POINTS = 3000;       // random pixels tried per zone (some are masked out)
var P_MIN = 0.6;           // export only points at or above this tea probability
var TREES = 200;
var VEG = [5, 6, 8, 9, 10, 11, 12, 13];   // LULC v4: crops, trees, cropping intensity, shrubs, plantation

var N_HARM = 2;
var HARM_BANDS = ['NDVI', 'VH', 'VV'];
var USE_CANOPY = true;
var SELECTED_20 = ['B8_var','B2','B5','H_VV_c','B12','NDVI_m9','B8_contrast','canopy_h','B11','H_NDVI_b1',
                   'NDVI_p90','B3','VV_med','NDVI_m1','B8','NDVI_m11','H_NDVI_a1','H_VH_c','H_NDVI_b2','H_NDVI_amp1'];
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year', 'poly_id', 'uid', 'NDVI_nobs', 'cell', 'zone'];

// guard: a zone must not also be a test cell
MINE_CELLS.forEach(function (c) {
  if (TEST_CELLS.indexOf(c) >= 0) { throw new Error('cell ' + c + ' is in both MINE_CELLS and TEST_CELLS'); }
});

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

// ---------- MODEL (trained without the test cells) ----------
var tea = ee.FeatureCollection(POOL_TEA);
var hn = ee.FeatureCollection(POOL_HN).filter(ee.Filter.inList('cell', TEST_CELLS).not());
var train = tea.merge(hn);
print('training rows (tea pool + hard negatives outside the test cells)', train.size());
var clf = ee.Classifier.smileRandomForest({numberOfTrees: TREES, seed: 42})
  .setOutputMode('PROBABILITY')
  .train({features: train, classProperty: 'class', inputProperties: SELECTED_20});

// ---------- ZONES ----------
var allLabels = ee.FeatureCollection(IN_REGION.dibrugarh).merge(ee.FeatureCollection(IN_REGION.darjeeling))
  .merge(ee.FeatureCollection(IN_REGION.nilgiris));
var labelled = ee.Image(0).paint(allLabels, 1);            // labelled polygons are never mined
var lulc = ee.Image(LULC).select('predicted_label').rename('lulc');
var veg = lulc.remap(VEG, ee.List.repeat(1, VEG.length), 0);

var zones = [];
MINE_CELLS.forEach(function (c) {
  var ll = c.split('_').map(Number);
  zones.push({name: 'cell_' + c, mode: 'no_tea', geom: ee.Geometry.Rectangle([ll[0], ll[1], ll[0] + 1, ll[1] + 1])});
});
Object.keys(IN_REGION).forEach(function (r) {
  zones.push({name: r, mode: 'in_region',
              geom: ee.FeatureCollection(IN_REGION[r]).geometry().bounds().buffer(BUFFER_M).bounds()});
});

zones.forEach(function (z) {
  var img = buildFeatures(z.geom, YEAR).select(SELECTED_20).addBands(lulc)
    .updateMask(veg.eq(1)).updateMask(labelled.not());
  var pts = img.sample({region: z.geom, scale: 30, numPixels: N_POINTS, seed: 7,
                        geometries: true, tileScale: 4})
    .classify(clf, 'p')
    .filter(ee.Filter.gte('p', P_MIN))
    .map(function (f) { return f.set('zone', z.name, 'mode', z.mode); });
  Export.table.toDrive({collection: pts, description: 'mining_points_' + z.name, fileFormat: 'CSV',
                        selectors: ['zone', 'mode', 'p', 'lulc', '.geo']});
});
print('Tasks tab: one mining_points_* export per zone. Run them, download the CSVs into data/review/.');
