from types import SimpleNamespace
import unittest
from tplmachine.research.sdk_api import describe


class PublicApiTests(unittest.TestCase):
    def test_public_presence_never_promotes_runtime_support(self):
        def cumsum(value,*,axes):
            """Public scan.\n\nLonger details."""
        result=describe(['cumsum','missing','cumsum'],SimpleNamespace(cumsum=cumsum))
        found,missing=result['operations']
        self.assertTrue(found['available']);self.assertFalse(found['npu_verified'])
        self.assertFalse(found['compiled']);self.assertEqual(found['doc_summary'],'Public scan.')
        self.assertFalse(missing['available']);self.assertEqual(len(result['operations']),2)

    def test_discovery_is_bounded_and_does_not_invoke_the_operation(self):
        def exp():raise AssertionError('metadata discovery must not execute an operation')
        self.assertTrue(describe(['exp'],SimpleNamespace(exp=exp))['operations'][0]['available'])
        for names in ([],['_private'],['a.b'],['x']*65,[str(i) for i in range(65)]):
            with self.subTest(names=names[:2]),self.assertRaises(ValueError):describe(names,SimpleNamespace())


if __name__=='__main__':unittest.main()
