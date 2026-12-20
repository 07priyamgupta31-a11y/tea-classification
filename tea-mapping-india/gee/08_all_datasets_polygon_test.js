// ============================================================
// Step 2 of 2: polygon-wise train-test on all four datasets:
//   dibrugarh, darjeeling, nilgiris (tea + non-tea) and hardneg (non-tea only: random + coffee).
// Split is by WHOLE POLYGON (not 5 km blocks): about 70% of polygons train, 30% test,
// separately for each region x class. A polygon is never in both train and test.
// NOTE: neighbouring polygons can fall on both sides, so this split is more optimistic than blocks.
// ============================================================

// ---------- SETTINGS ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var POOL_TEA = ROOT + 'tea_pool_v3';          // 2023 pool, three regions
var POOL_HN  = ROOT + 'hard_neg_pool';        // made by hard_neg_pool.js (2023)
var SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];  // if a task runs out of memory, use 5 seeds per run
var TRAIN_FRAC = 0.7;
var TREES = 200;
var COFFEE_CELL = '75_12';                    // 1-degree cell treated as coffee (Coorg)

var SELECTED_20 = ['B8_var','B2','B5','H_VV_c','B12','NDVI_m9','B8_contrast','canopy_h','B11','H_NDVI_b1',
                   'NDVI_p90','B3','VV_med','NDVI_m1','B8','NDVI_m11','H_NDVI_a1','H_VH_c','H_NDVI_b2','H_NDVI_amp1'];
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year', 'poly_id', 'uid', 'NDVI_nobs', 'cell', 'dset', 'grp'];

// ---------- DATA ----------
var tea = ee.FeatureCollection(POOL_TEA);
var hn = ee.FeatureCollection(POOL_HN);
var ALL_53 = tea.first().propertyNames().removeAll(NOT_FEATURES).sort();
print('features in the tea pool (expected 53)', ALL_53.size());
print('features in the hard-negative pool (expected 53)',
      hn.first().propertyNames().removeAll(NOT_FEATURES).size());

// dset = dataset name used for reporting; grp = what the split is stratified on
tea = tea.map(function (f) {
  return f.set('dset', f.get('region'),
               'grp', ee.String(f.get('region')).cat('_').cat(ee.Number(f.get('class')).format('%d')));
});
hn = hn.map(function (f) {
  var coffee = ee.String(f.get('cell')).equals(COFFEE_CELL);
  var d = ee.String(ee.Algorithms.If(coffee, 'hardneg_coffee', 'hardneg_other'));
  return f.set('dset', d, 'grp', d.cat('_0'));
});
var data = tea.merge(hn).filter(ee.Filter.notNull(ALL_53));
print('rows per dataset', data.aggregate_histogram('dset'));
print('polygons per dataset', ee.Dictionary(['dibrugarh', 'darjeeling', 'nilgiris', 'hardneg_coffee', 'hardneg_other']
  .reduce(function (acc, d) {
    return ee.Dictionary(acc).set(d, data.filter(ee.Filter.eq('dset', d)).aggregate_array('uid').distinct().size());
  }, ee.Dictionary({}))));
print('tea share of all rows', data.aggregate_mean('class'));

// ---------- SPLIT BY POLYGON ----------
var GROUPS = ['dibrugarh_0', 'dibrugarh_1', 'darjeeling_0', 'darjeeling_1', 'nilgiris_0', 'nilgiris_1',
              'hardneg_coffee_0', 'hardneg_other_0'];
function split(seed) {
  var trainIds = ee.List([]);
  GROUPS.forEach(function (g) {
    var ids = data.filter(ee.Filter.eq('grp', g)).aggregate_array('uid').distinct().shuffle(seed);
    trainIds = trainIds.cat(ids.slice(0, ids.size().multiply(TRAIN_FRAC).round()));
  });
  var inTrain = ee.Filter.inList('uid', trainIds);
  return {train: data.filter(inTrain), test: data.filter(inTrain.not())};
}

function fit(rows, feats) {
  return ee.Classifier.smileRandomForest({numberOfTrees: TREES, seed: 42})
    .setOutputMode('PROBABILITY')
    .train({features: rows, classProperty: 'class', inputProperties: feats});
}

// ---------- RUN: one count table per model (dataset | true class | probability bin 0-9) ----------
var out = [];
SEEDS.forEach(function (seed) {
  var sp = split(seed);
  [['f20', SELECTED_20], ['f53', ALL_53]].forEach(function (arm) {
    var scored = sp.test.classify(fit(sp.train, arm[1]), 'p').map(function (f) {
      var bin = ee.Number(f.get('p')).multiply(10).floor().min(9).int();
      return f.set('key', ee.String(f.get('dset')).cat('|')
        .cat(ee.Number(f.get('class')).format('%d')).cat('|').cat(bin.format('%d')));
    });
    out.push(ee.Feature(null, {
      seed: seed, arm: arm[0],
      train_rows: sp.train.size(), test_rows: sp.test.size(),
      counts: scored.aggregate_histogram('key')
    }));
  });
});

Export.table.toDrive({
  collection: ee.FeatureCollection(out),
  description: 'all_datasets_polygon_test_seeds_' + SEEDS[0] + '_to_' + SEEDS[SEEDS.length - 1],
  fileFormat: 'CSV',
  selectors: ['seed', 'arm', 'train_rows', 'test_rows', 'counts']
});
print('Tasks tab > Run, then upload the CSV.');
