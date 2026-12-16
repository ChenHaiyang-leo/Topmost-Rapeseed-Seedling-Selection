import unittest
import numpy as np
from main import demo,run
from plants import rank
from metrics import detection,evaluate
from junction import analyze,points


def graph(*pairs):
    return rank({1:10,2:20,3:30},[dict(status='inter',upper=a,lower=b) for a,b in pairs])


class Tests(unittest.TestCase):
    def test_pipeline(self):
        rgb,organs,truth = demo()
        for k in range(4):
            r,out = run(np.rot90(rgb,k).copy(),tuple(np.rot90(m,k) for m in organs))
            self.assertEqual(len(r['pairs']),1)
            self.assertEqual(r['ranking'][0]['tier'],1)
            self.assertGreater((out['top']&np.rot90(truth,k)).sum()/truth.sum(),.9)

    def test_support(self):
        rgb,organs,_ = demo()
        fg = np.logical_or.reduce(organs)
        for n in [6,7]:
            fg[290:293,269:272] = np.arange(9).reshape(3,3)<n
            r = analyze(rgb,fg,organs)[-1]
            self.assertEqual(next(j for j in r if j['kind']=='crossover')['status'],
                             'local' if n==7 else 'undetermined')

    def test_topology(self):
        m = np.zeros((11,11),bool)
        m[5,:] = m[5:,5] = True
        self.assertEqual(list(points(m)),[(5,5)])

    def test_cycle(self):
        rows = graph((1,2),(2,3),(3,1))['ranking']
        self.assertTrue(all(r['cycle'] and r['tier']==2 for r in rows))

    def test_conflict(self):
        r = graph((1,2),(1,2),(2,1))['ranking'][0]
        self.assertEqual((r['tier'],r['id'],r['N'],r['R']),(2,1,3,1/3))

    def test_chain(self):
        self.assertEqual(graph((1,2),(2,3))['top'],1)
        self.assertEqual(graph()['top'],3)

    def test_metrics(self):
        self.assertEqual(detection([(1,1),(1,2)],[(1,1)])['precision'],50)
        self.assertEqual(evaluate([(True,[1,1,1,0],[1]*4)])['LES'],100)


if __name__=='__main__':
    unittest.main()
