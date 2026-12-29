import unittest
from unittest.mock import patch
from dataclasses import dataclass
from domain_specific_agent import GeminiDomainAgent, ContractError, GeminiClient, GeminiError

@dataclass(frozen=True)
class Product:
    product_id:str
    title:str
    description:str=""
    category:str="Makeup"
@dataclass(frozen=True)
class Candidate:
    product:Product
@dataclass(frozen=True)
class Ranked:
    candidate:Candidate
    score:float

class Scripted:
    def __init__(self,*responses):
        self.responses=list(responses)
        self.calls=[]
    def generate_json(self,system,payload,schema):
        self.calls.append(payload)
        return self.responses.pop(0)

def row(pid,title,score=.5,description="",category="Makeup"):
    return Ranked(Candidate(Product(pid,title,description,category)),score)

PLAN={"mode":"shortlist","criteria":[{"rule_id":"fragrance_free","query_quote":"fragrance free"}]}
def synth(*ids):
    return {"selected_ids":list(ids),"groups":[]}

class AgentTests(unittest.TestCase):
    def test_plan_tool_synthesize(self):
        llm=Scripted(PLAN,synth("B","A"))
        entries=[row("A","Foundation",.55),row("B","Fragrance-free Foundation",.5)]
        out=GeminiDomainAgent(llm).refine(entries,"fragrance free foundation",2)
        self.assertEqual(out.llm_calls,2)
        self.assertEqual(out.active_rules,("fragrance_free",))
        self.assertEqual(out.items[0].evidence[0].status,"catalog_claim")
        self.assertAlmostEqual(out.items[0].adjusted_score,.65)
        self.assertEqual(out.ranked_products(),[entries[1],entries[0]])
        self.assertEqual(llm.calls[1]["candidates"][0]["id"],"B")
        self.assertNotIn("description",llm.calls[1]["candidates"][0])
    def test_hallucinated_id_rejected(self):
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(PLAN,synth("FAKE"))).refine([row("A","Foundation")],"fragrance free",1)
    def test_hallucinated_criterion_rejected(self):
        bad={"mode":"shortlist","criteria":[{"rule_id":"invalid","query_quote":"fragrance free"}]}
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(bad)).refine([row("A","Foundation")],"fragrance free",1)
    def test_quote_not_found(self):
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(PLAN)).refine([row("A","Foundation")],"foundation",1)
    def test_negative_preference(self):
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(PLAN)).refine([row("A","Foundation")],"not fragrance free",1)
    def test_empty_no_calls(self):
        llm=Scripted()
        out=GeminiDomainAgent(llm).refine([],"foundation",1)
        self.assertEqual(out.llm_calls,0)
        self.assertEqual(llm.calls,[])
    def test_category_groups(self):
        plan={"mode":"category_groups","criteria":[]}
        groups=[{"category":"Makeup","product_ids":["A"]},{"category":"Hair Care","product_ids":["B"]}]
        responses={"selected_ids":["A","B"],"groups":groups}
        entries=[row("A","Foundation"),row("B","Shampoo",category="Hair Care")]
        out=GeminiDomainAgent(Scripted(plan,responses)).refine(entries,"group by category",2)
        self.assertEqual(list(out.groups),groups)
    def test_incorrect_group_rejected(self):
        plan={"mode":"category_groups","criteria":[]}
        responses={"selected_ids":["A"],"groups":[{"category":"Hair Care","product_ids":["A"]}]}
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(plan,responses)).refine([row("A","Foundation")],"group by category",1)
    def test_duplicate_selection_rejected(self):
        with self.assertRaises(ContractError):
            GeminiDomainAgent(Scripted(PLAN,synth("A","A"))).refine([row("A","Foundation"),row("B","Brush")],"fragrance free",2)
    def test_unknown_catalog_claim(self):
        result=GeminiDomainAgent(Scripted(PLAN,synth("A"))).refine([row("A","Foundation")],"fragrance free",1)
        self.assertEqual(result.items[0].evidence[0].status,"unknown")
        self.assertEqual(result.items[0].adjusted_score,.5)
    def test_llm_transport_schema(self):
        client=GeminiClient("gemini-test","fake-key")
        with patch.object(client,"_request",return_value={"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":'{"ok":true}'}]}}]}) as request:
            data=client.generate_json("system",{"input":"test"},{"type":"OBJECT"})
            self.assertEqual(data,{"ok":True})
            self.assertEqual(request.call_args.args[0],"/models/gemini-test:generateContent")
            self.assertEqual(request.call_args.args[1]["generationConfig"]["responseMimeType"],"application/json")
    def test_incomplete_response(self):
        client=GeminiClient("gemini-test","fake-key")
        with patch.object(client,"_request",return_value={"candidates":[{"finishReason":"MAX_TOKENS"}]}):
            with self.assertRaises(GeminiError):
                client.generate_json("system",{},{"type":"OBJECT"})
    def test_raw_query_overrides_parsed_keywords(self):
        parsed = type("Q", (), {"keywords": "foundation"})()
        result = GeminiDomainAgent(Scripted(PLAN, synth("A"))).refine(
            [row("A", "Fragrance-free Foundation")],
            parsed,
            1,
            raw_query="show me fragrance free foundation",
        )
        self.assertEqual(result.active_rules, ("fragrance_free",))
if __name__=="__main__":
    unittest.main()
