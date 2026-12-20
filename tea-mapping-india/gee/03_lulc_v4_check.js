// Which LULC v4 classes do the labelled tea / non-tea polygons fall in?
// Path and class codes taken from the CoRE stack backend code on GitHub
// (utilities/constants.py). Classes: 1 built-up, 2-4 water, 5 crops, 6 trees,
// 7 barren, 8-11 cropping intensity, 12 shrubs/scrubs, 13 plantation.
var LULC_V4_ASSET =
  'projects/corestack-datasets/assets/datasets/lulc_v4/pan_india/lulc_v4_2023_2024';

var ROOT = 'projects/tea-classification-517910/assets/';
var REGIONS = {
  Dibrugarh: 'dibrugarh',
  Darjeeling: 'darjeeling_v3',
  Nilgiris: 'nilgiris'
};

var raw = ee.Image(LULC_V4_ASSET);
print('LULC v4 bands', raw.bandNames());
print('LULC v4 properties', raw);

// -1 = pixel has no LULC value
var lulc = raw.select('predicted_label').unmask(-1).rename('lulc');

var all = ee.FeatureCollection([]);
Object.keys(REGIONS).forEach(function (name) {
  // 'tea' is stored as true/false; is_tea is the same thing as 1/0
  var fc = ee.FeatureCollection(ROOT + REGIONS[name]).map(function (f) {
    return f.set('region', name,
                 'is_tea', ee.Algorithms.If(f.get('tea'), 1, 0),
                 'polygon_key', f.get('system:index'));
  });
  all = all.merge(fc);

  // Check these match your label counts before trusting anything else
  print(name + ': polygons by is_tea (1 = tea)', fc.aggregate_histogram('is_tea'));

  [1, 0].forEach(function (v) {
    var hist = lulc.reduceRegion({
      reducer: ee.Reducer.frequencyHistogram(),
      geometry: fc.filter(ee.Filter.eq('is_tea', v)).geometry(),
      scale: 10,
      maxPixels: 1e9,
      tileScale: 4
    }).get('lulc');
    print(name + (v ? ' TEA' : ' NON-TEA') + ': pixels per LULC class', hist);
  });
});

// One row per polygon, for analysis outside GEE
var perPolygon = lulc.reduceRegions({
  collection: all,
  reducer: ee.Reducer.frequencyHistogram().setOutputs(['histogram']),
  scale: 10,
  tileScale: 4
});

Export.table.toDrive({
  collection: perPolygon,
  description: 'lulc_v4_by_polygon',
  fileFormat: 'CSV',
  selectors: ['region', 'polygon_key', 'id', 'is_tea', 'histogram']
});
