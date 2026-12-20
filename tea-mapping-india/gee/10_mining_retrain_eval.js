// ============================================================
// 10: HARD-NEGATIVE MINING, step 3. Retrain with the reviewed mined negatives and compare with
// the baseline on a test set that mining never touched.
//
// Test set (identical for both arms):
//   * tea regions: 30% of 5 km blocks per region held out (same rule as 04_combined_model.js)
//   * hard-negative polygons in TEST_CELLS (never mined, never trained on): reported as false-tea rate
// Arms:
//   baseline : tea pool (train blocks) + hard-negative polygons outside TEST_CELLS
//   mined    : baseline + reviewed mined non-tea circles (mined_pool, verdict = nontea)
// Mined rows that fall inside a held-out block are dropped (never trained on, never tested on).
// Run 06_hard_neg_pool.js on the reviewed candidates first (HARD_NEG = reviewed asset,
// ID_FIELD = 'cand_id', VERDICT_FILTER = 'nontea', OUT_ASSET = ROOT + 'mined_pool').
// ============================================================

// ---------- SETTINGS ----------
var ROOT = 'projects/tea-classification-517910/assets/';
var POOL_TEA = ROOT + 'tea_pool_v3';
var POOL_HN = ROOT + 'hard_neg_pool';
var POOL_MINED = ROOT + 'mined_pool';
var REGIONS = ['dibrugarh', 'darjeeling', 'nilgiris'];
var TEST_CELLS = ['88_21', '86_21', '77_29', '75_31', '75_33', '78_30', '77_30', '75_12', '76_32', '79_24', '74_29', '89_21'];
var COFFEE_CELL = '75_12';
var SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
var TEST_FRAC = 0.3;
var TREES = 200;

var SELECTED_20 = ['B8_var','B2','B5','H_VV_c','B12','NDVI_m9','B8_contrast','canopy_h','B11','H_NDVI_b1',
                   'NDVI_p90','B3','VV_med','NDVI_m1','B8','NDVI_m11','H_NDVI_a1','H_VH_c','H_NDVI_b2','H_NDVI_amp1'];
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year', 'poly_id', 'uid', 'NDVI_nobs', 'cell', 'zone', 'dset', 'grp'];

// ---------- DATA ----------
var tea = ee.FeatureCollection(POOL_TEA).map(function (f) {
  return f.set('dset', f.get('region'),
               'grp', ee.String(f.get('region')).cat('_').cat(ee.String(ee.Algorithms.String(f.get('block')))));
});
var ALL_53 = tea.first().propertyNames().removeAll(NOT_FEATURES).sort();
tea = tea.filter(ee.Filter.notNull(ALL_53));

var hn = ee.FeatureCollection(POOL_HN).filter(ee.Filter.notNull(ALL_53));
var hnTrain = hn.filter(ee.Filter.inList('cell', TEST_CELLS).not());
var hnTest = hn.filter(ee.Filter.inList('cell', TEST_CELLS)).map(function (f) {
  return f.set('dset', ee.Algorithms.If(ee.String(f.get('cell')).equals(COFFEE_CELL), 'hn_test_coffee', 'hn_test_other'));
});

// mined rows: 'zone' is a region name for in-region mining, otherwise a cell name
var mined = ee.FeatureCollection(POOL_MINED).filter(ee.Filter.notNull(ALL_53)).map(function (f) {
  return f.set('grp', ee.String(f.get('zone')).cat('_').cat(ee.String(ee.Algorithms.String(f.get('block')))));
});

print('tea rows', tea.size(), 'hard-neg train rows', hnTrain.size(), 'hard-neg TEST rows', hnTest.size(),
      'mined rows', mined.size());
print('mined rows per zone', mined.aggregate_histogram('zone'));
print('mined rows must not sit in test cells (expect 0)',
      mined.filter(ee.Filter.inList('cell', TEST_CELLS)).size());
print('test polygons per dataset (hard negatives)',
      hnTest.aggregate_array('uid').distinct().size());

// ---------- SPLIT (blocks per region, as in 04_combined_model.js) ----------
function pickBlocks(rows, fraction, seed) {
  var keys = ee.FeatureCollection(rows.aggregate_array('grp').distinct().sort()
      .map(function (k) { return ee.Feature(null, {k: k}); }))
      .randomColumn('r', seed).sort('r').aggregate_array('k');
  return keys.slice(0, ee.Number(keys.size()).multiply(fraction).round().max(1));
}
function split(seed) {
  var held = ee.List([]);
  REGIONS.forEach(function (r) {
    held = held.cat(pickBlocks(tea.filter(ee.Filter.eq('region', r)), TEST_FRAC, seed));
  });
  var inHeld = ee.Filter.inList('grp', held);
  return {
    teaTrain: tea.filter(inHeld.not()), teaTest: tea.filter(inHeld),
    minedKept: mined.filter(inHeld.not())          // drops mined rows inside held-out blocks
  };
}

function fit(rows) {
  return ee.Classifier.smileRandomForest({numberOfTrees: TREES, seed: 42})
    .setOutputMode('PROBABILITY')
    .train({features: rows, classProperty: 'class', inputProperties: SELECTED_20});
}

// ---------- RUN: counts per dataset | true class | probability bin ----------
var out = [];
SEEDS.forEach(function (seed) {
  var sp = split(seed);
  var test = sp.teaTest.merge(hnTest);
  var arms = {
    baseline: sp.teaTrain.merge(hnTrain),
    mined: sp.teaTrain.merge(hnTrain).merge(sp.minedKept)
  };
  Object.keys(arms).forEach(function (arm) {
    var scored = test.classify(fit(arms[arm]), 'p').map(function (f) {
      var bin = ee.Number(f.get('p')).multiply(10).floor().min(9).int();
      return f.set('key', ee.String(f.get('dset')).cat('|')
        .cat(ee.Number(f.get('class')).format('%d')).cat('|').cat(bin.format('%d')));
    });
    out.push(ee.Feature(null, {seed: seed, arm: arm, train_rows: arms[arm].size(),
                               test_rows: test.size(), counts: scored.aggregate_histogram('key')}));
  });
});

Export.table.toDrive({
  collection: ee.FeatureCollection(out),
  description: 'mining_retrain_eval_seeds_' + SEEDS[0] + '_to_' + SEEDS[SEEDS.length - 1],
  fileFormat: 'CSV', selectors: ['seed', 'arm', 'train_rows', 'test_rows', 'counts']
});
print('Tasks tab > Run, then: python -m tea_mapping.mining_eval <csv>');
