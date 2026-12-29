from dataclasses import dataclass
import unittest
from domain_specific_agent import DomainSpecificAgent

@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    description: str = ""
    category: str = "Makeup"

@dataclass(frozen=True)
class Candidate:
    product: Product
    similarity: float = .5

@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float

def ranked(pid, title, score=.5, description="", category="Makeup"):
    return Ranked(Candidate(Product(pid, title, description, category)), score)

class TestDomainAgent(unittest.TestCase):
    def setUp(self):
        self.agent = DomainSpecificAgent()

    def test_claim_reranks(self):
        a, b = ranked("A", "Foundation", .55), ranked("B", "Fragrance-free foundation", .5)
        result = self.agent.refine([a,b], "fragrance free foundation")
        self.assertEqual([x.product_id for x in result.items], ["B","A"])
        self.assertEqual(result.items[0].evidence[0].status, "catalog_claim")
        self.assertEqual(result.items[0].original, b)
        self.assertAlmostEqual(result.ranked_products()[0].score, .65)
        self.assertEqual(b.score, .5)

    def test_negation_priority(self):
        x = ranked("A","Waterproof mascara",description="not waterproof")
        result=self.agent.refine([x],"waterproof mascara")
        self.assertEqual(result.items[0].evidence[0].status,"conflicting_claim")
        self.assertAlmostEqual(result.items[0].adjusted_score,.35)

    def test_missing_is_unknown(self):
        result=self.agent.refine([ranked("A","Foundation")],"fragrance free")
        self.assertEqual(result.items[0].evidence[0].status,"unknown")
        self.assertEqual(result.items[0].adjusted_score,.5)

    def test_no_rules_passthrough(self):
        items=[ranked("B","Foundation",.6),ranked("A","Brush",.6)]
        self.assertEqual(self.agent.refine(items,"foundation").ranked_products(),items)

    def test_negative_query(self):
        result=self.agent.refine([ranked("A","Waterproof mascara")],"not waterproof")
        self.assertFalse(result.active_rules)

    def test_non_applicable(self):
        x=ranked("A","Waterproof perfume",category="Fragrance")
        self.assertEqual(self.agent.refine([x],"waterproof").items[0].evidence[0].status,"not_applicable")

    def test_bounds_empty_duplicate_invalid(self):
        self.assertEqual(self.agent.refine([],"waterproof").ranked_products(),[])
        x=ranked("A","Waterproof mascara",.99)
        self.assertEqual(self.agent.refine([x],"waterproof").items[0].adjusted_score,1)
        with self.assertRaises(ValueError):
            self.agent.refine([x,x],"waterproof")
        with self.assertRaises(ValueError):
            self.agent.refine([ranked("X","Foundation",float("nan"))],"foundation")

    def test_word_boundary(self):
        result=self.agent.refine([ranked("A","nonwaterproof mascara")],"waterproof")
        self.assertEqual(result.items[0].evidence[0].status,"unknown")

if __name__ == "__main__":
    unittest.main()
