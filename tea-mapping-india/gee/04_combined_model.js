// Combined tea / non-tea model: all regions together, run in GEE.
// Uses tea_pool_v3 (2023 only). Change ONLY the MODE line below:
//   'check'  ->  'evaluate'  ->  'select'

// ---------- SETTINGS ----------
var POOL = 'projects/tea-classification-517910/assets/tea_pool_v3';
var LABEL = 'class', REGION = 'region', BLOCK = 'block', YEAR = 'year';
// columns that are NOT model inputs ('class' is the answer itself)
var NOT_FEATURES = ['system:index', 'class', 'region', 'block', 'year',
                    'poly_id', 'uid', 'NDVI_nobs'];
var REGIONS = ['dibrugarh', 'darjeeling', 'nilgiris'];

var MODE = 'check';   // 'check' -> 'evaluate' -> 'select'
var SEEDS = [1, 2, 3, 4, 5];
var TREES = 200;
var USE_FEATURES = null; // evaluate only: null = all, or ['NDVI', ...]

// ---------- DATA ----------
var raw = ee.FeatureCollection(POOL);
print('columns', raw.first().propertyNames());
print('rows per region', raw.aggregate_histogram(REGION));
print('rows per year', raw.aggregate_histogram(YEAR));

var FEATURES = raw.first().propertyNames().removeAll(NOT_FEATURES).sort();
print('number of features (expected 53)', FEATURES.size());
print('features', FEATURES);

var data = raw.filter(ee.Filter.notNull(FEATURES)).map(function (f) {
  return f.set('cls', ee.Algorithms.If(f.get(LABEL), 1, 0),
               'grp', ee.String(f.get(REGION)).cat('_')
                        .cat(ee.String(ee.Algorithms.String(f.get(BLOCK)))));
});
print('rows before / after removing gaps', [raw.size(), data.size()]);
print('class values', data.aggregate_histogram(LABEL));
REGIONS.forEach(function (r) {
  print(r + ': polygons per class', data.filter(ee.Filter.eq(REGION, r))
      .distinct(['poly_id', LABEL]).aggregate_histogram(LABEL));
});

// ---------- SPLITS: whole 5 km blocks, all years together ----------
function pickBlocks(rows, fraction, seed) {
  var keys = ee.FeatureCollection(rows.aggregate_array('grp').distinct().sort()
      .map(function (k) { return ee.Feature(null, {k: k}); }))
      .randomColumn('r', seed).sort('r').aggregate_array('k');
  var n = ee.Number(keys.size()).multiply(fraction).round().max(1);
  return keys.slice(0, n);
}

// picks the same fraction of blocks inside every region
function split(rows, fraction, seed) {
  var held = ee.List([]);
  REGIONS.forEach(function (r) {
    held = held.cat(pickBlocks(rows.filter(ee.Filter.eq(REGION, r)),
                               fraction, seed));
  });
  var inHeld = ee.Filter.inList('grp', held);
  return {held: rows.filter(inHeld), rest: rows.filter(inHeld.not())};
}

function train(rows, feats) {
  return ee.Classifier.smileRandomForest({numberOfTrees: TREES, seed: 42})
      .train({features: rows, classProperty: 'cls', inputProperties: feats});
}

// balanced accuracy for all regions together and each region (-1 = no data)
function score(testRows, model, info) {
  var pred = testRows.classify(model, 'pred');
  return ['All'].concat(REGIONS).map(function (r) {
    var s = r === 'All' ? pred : pred.filter(ee.Filter.eq(REGION, r));
    var tea = s.filter(ee.Filter.eq('cls', 1));
    var non = s.filter(ee.Filter.eq('cls', 0));
    var nT = tea.size(), nN = non.size();
    var ok = nT.gt(0).and(nN.gt(0));
    var recT = ee.Algorithms.If(nT.gt(0), tea.aggregate_mean('pred'), -1);
    var recN = ee.Algorithms.If(nN.gt(0),
        ee.Number(1).subtract(non.aggregate_mean('pred')), -1);
    var ba = ee.Algorithms.If(ok,
        ee.Number(recT).add(ee.Number(recN)).divide(2), -1);
    return ee.Feature(null, info).set(
        'region', r, 'ba', ba, 'tea_recall', recT, 'nontea_recall', recN,
        'tea_points', nT, 'nontea_points', nN,
        'blocks', s.aggregate_array('grp').distinct().size());
  });
}

function save(rows, name) {
  Export.table.toDrive({
    collection: ee.FeatureCollection(rows), description: name,
    fileFormat: 'CSV',
    selectors: ['seed', 'set', 'removed', 'n_features', 'region', 'ba',
                'tea_recall', 'nontea_recall', 'tea_points', 'nontea_points',
                'blocks', 'kept']
  });
}

// ---------- EVALUATE: combined model, tested overall and by region ----------
if (MODE === 'evaluate') {
  var feats = USE_FEATURES ? ee.List(USE_FEATURES) : FEATURES;
  var rows = [];
  SEEDS.forEach(function (seed) {
    var s = split(data, 0.3, seed);
    rows = rows.concat(score(s.held, train(s.rest, feats), {
      seed: seed, set: 'test', removed: 0, n_features: feats.size(),
      kept: feats.join(' ')
    }));
  });
  save(rows, 'combined_evaluate');
}

// ---------- SELECT: remove features one at a time ----------
// Per seed: test blocks are set aside, the rest is split into train and
// validation. Features are ranked on train only, least useful removed first.
if (MODE === 'select') {
  var N = 53; // feature count
  SEEDS.forEach(function (seed) {
    var outer = split(data, 0.3, seed);
    var inner = split(outer.rest, 0.3, seed + 100);
    var imp = ee.Dictionary(
        train(inner.rest, FEATURES).explain().get('importance'));
    var ordered = imp.keys().sort(imp.values()); // least important first
    var rows = [];
    for (var k = 0; k < N; k++) {
      var kept = ordered.slice(k);
      var model = train(inner.rest, kept);
      var info = {seed: seed, removed: k, n_features: kept.size(),
                  kept: kept.join(' ')};
      info.set = 'validation';
      rows = rows.concat(score(inner.held, model, info));
      info.set = 'test';
      rows = rows.concat(score(outer.held, model, info));
    }
    save(rows, 'select_seed' + seed);
  });
}
