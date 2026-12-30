import itertools
import unittest

import numpy as np

from crowdselect.report import intervals, summarize
from crowdselect.selection import exact, random_order, select_pool


def unit_vectors(k, dim=5, seed=0):
    z = np.random.default_rng(seed).normal(size=(k, dim))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


class SelectionTest(unittest.TestCase):
    def test_exact_objectives_match_brute_force(self):
        z, m, sigma = unit_vectors(7), 3, 1.2
        kernel = np.exp(-((z[:, None] - z[None]) ** 2).sum(-1) / (2 * sigma ** 2))

        def mean_error(s):
            return ((z[s].mean(0) - z.mean(0)) ** 2).sum()

        def mmd(s):
            return kernel.mean() - 2 * kernel[:, s].mean() + kernel[np.ix_(s, s)].mean()

        def cover(s):
            return ((z[:, None] - z[s][None]) ** 2).sum(-1).min(1).mean()

        chosen = exact(z, m, sigma)
        subsets = [list(s) for s in itertools.combinations(range(len(z)), m)]
        for name, objective in [('MEAN', mean_error), ('DIST', mmd), ('COVER', cover)]:
            self.assertAlmostEqual(objective(chosen[name]), min(map(objective, subsets)))

    def test_near_keeps_the_answers_closest_to_the_center(self):
        z = unit_vectors(8, seed=1)
        config = dict(retention=[0.25], random_seeds=[42])
        records = select_pool(dict(id='x', crowd='Human'), z, 1.0, config)
        order = np.argsort(((z - z.mean(0)) ** 2).sum(1)).tolist()
        selected = {r['method']: r['selected_indices'] for r in records}
        self.assertEqual(selected['NEAR'], sorted(order[:2]))
        self.assertEqual(selected['NEAR-1'], order[:1])
        self.assertEqual(selected['EXTRACT'], order[:1])

    def test_random_order_is_deterministic(self):
        self.assertEqual(random_order(9, 'LLM', 'x', 42), random_order(9, 'LLM', 'x', 42))


class StatisticsTest(unittest.TestCase):
    def test_random_seeds_are_averaged_before_bootstrap(self):
        def row(identity, method, ratio, score):
            return dict(backend='QWEN', crowd='Human', id=identity, method=method, ratio=ratio,
                        score=score, input_quality=score, candidate_tokens=0)
        records = []
        for identity in ('a', 'b'):
            records.append(row(identity, 'ALL', 1.0, 10.0))
            records.extend(row(identity, 'RANDOM', 0.25, s) for s in (7.0, 8.0, 9.0))
        interval, = intervals(records, draws=100)
        self.assertEqual((interval['difference'], interval['low'], interval['high']), (-2.0, -2.0, -2.0))
        self.assertEqual({r['instances'] for r in summarize(records)}, {2})


if __name__ == '__main__':
    unittest.main()
