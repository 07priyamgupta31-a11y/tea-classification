// Run AFTER 01_build_pool.js has finished exporting the pool asset
// (for several years, merge the year pools first).
var POOL = 'projects/tea-classification-517910/assets/tea_pool_v3';

var pool = ee.FeatureCollection(POOL);
print('rows', pool.size());
print('one row (check the column names)', pool.first());

Export.table.toDrive({
  collection: pool,
  description: 'tea_pool_v3_csv',
  fileFormat: 'CSV'
});
// Then: Tasks tab > Run > download the CSV from Google Drive > upload it here.
