// Feature removal, light version. One run = one seed = one export task.
// Run it 5 times, changing only SEED (1, 2, 3, 4, 5).

var SEED = 1;
var TREES = 100;
// how many of the least important features are removed
var K_VALUES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48];

var POOL = 'projects/tea-classification-517910/assets/tea_pool_v3';
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year',
                    'poly_id', 'uid', 'NDVI_nobs'];
var REGIONS = ['dibrugarh', 'darjeeling', 'nilgiris'];

var raw = ee.FeatureCollection(POOL);
var FEATURES = raw.first().propertyNames().removeAll(NOT_FEATURES).sort();

var data = raw.filter(ee.Filter.notNull(FEATURES)).map(function (f) {
  return f.set('cls', ee.Algorithms.If(f.get('class'), 1, 0),
               'grp', ee.String(f.get('region')).cat('_')
                        .cat(ee.String(ee.Algorithms.String(f.get('block')))));
});

// same block splits as combined_model.js
function pickBlocks(rows, fraction, seed) {
  var keys = ee.FeatureCollection(rows.aggregate_array('grp').distinct().sort()
      .map(function (k) { return ee.Feature(null, {k: k}); }))
      .randomColumn('r', seed).sort('r').aggregate_array('k');
  var n = ee.Number(keys.size()).multiply(fraction).round().max(1);
  return keys.slice(0, n);
}
function split(rows, fraction, seed) {
  var held = ee.List([]);
  REGIONS.forEach(function (r) {
    held = held.cat(pickBlocks(rows.filter(ee.Filter.eq('region', r)),
                               fraction, seed));
  });
  var inHeld = ee.Filter.inList('grp', held);
  return {held: rows.filter(inHeld), rest: rows.filter(inHeld.not())};
}
function train(rows, feats) {
  return ee.Classifier.smileRandomForest({numberOfTrees: TREES, seed: 42})
      .train({features: rows, classProperty: 'cls', inputProperties: feats});
}

var outer = split(data, 0.3, SEED);
var inner = split(outer.rest, 0.3, SEED + 100);

// rank features using training blocks only (least important first)
var imp = ee.Dictionary(
    train(inner.rest, FEATURES).explain().get('importance'));
var ordered = imp.keys().sort(imp.values());

var scored = inner.held.map(function (f) { return f.set('set', 'validation'); })
    .merge(outer.held.map(function (f) { return f.set('set', 'test'); }));

var rows = K_VALUES.map(function (k) {
  var kept = ordered.slice(k);
  var pred = scored.classify(train(inner.rest, kept), 'pred')
      .map(function (f) {
        return f.set('key', ee.String(f.get('region')).cat('|')
            .cat(f.get('set')).cat('|')
            .cat(ee.Number(f.get('cls')).format('%d')).cat('|')
            .cat(ee.Number(f.get('pred')).format('%d')));
      });
  // one count of region | set | true class | predicted class per model
  return ee.Feature(null, {
    seed: SEED, removed: k, n_features: kept.size(),
    counts: pred.aggregate_histogram('key'), kept: kept.join(' ')
  });
});

Export.table.toDrive({
  collection: ee.FeatureCollection(rows),
  description: 'removal_seed' + SEED,
  fileFormat: 'CSV',
  selectors: ['seed', 'removed', 'n_features', 'counts', 'kept']
});
