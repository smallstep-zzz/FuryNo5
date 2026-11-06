import unittest,tempfile
from pathlib import Path
from tplmachine.research.catalog_bridge import catalog,import_catalog,connect

PACK=Path(__file__).resolve().parents[1]/'research_pack/20261107'
class CatalogBridgeTests(unittest.TestCase):
 def test_unmodified_catalog_and_idempotent_research_import(self):
  c=catalog(PACK);self.assertEqual(c.summary()['counts']['candidate'],23)
  with tempfile.TemporaryDirectory() as root:
   a=import_catalog(c,root);b=import_catalog(c,root);self.assertEqual(a['counts'],b['counts']);self.assertEqual(a['counts']['seeds'],65)
   db=connect(root);self.assertEqual(db.execute('select count(*) from local_results').fetchone()[0],0)
   for (params,) in db.execute('select parameters from seeds'):
    self.assertNotIn('upstream_listed_us',params);self.assertNotIn('upstream_derived_us',params)
   db.close()
