// ============================================================
// 02: EXPORT THE LABEL POLYGONS to GeoJSON so they can be stored in data/labels/.
// The labels were hand-drawn in QGIS and live as Earth Engine assets; this makes the repo
// self-contained. Run, start the three tasks, download from Drive into data/labels/.
// ============================================================
var ROOT = 'projects/tea-classification-517910/assets/';
var ASSETS = {
  dibrugarh: 'dibrugarh',        // property 'tea' true/false, 'id'
  darjeeling_v3: 'darjeeling_v3',
  nilgiris: 'nilgiris',
  hard_neg: 'hard_neg'           // 'id' only; every polygon is non-tea (random + coffee)
};
Object.keys(ASSETS).forEach(function (k) {
  var fc = ee.FeatureCollection(ROOT + ASSETS[k]);
  print(k + ': polygons', fc.size());
  Export.table.toDrive({collection: fc, description: 'labels_' + k, fileFormat: 'GeoJSON'});
});
