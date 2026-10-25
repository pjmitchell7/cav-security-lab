"""Invented CPU fixtures for003's one-line output primitive; no training."""
import ast
import copy
import inspect
import textwrap
import unittest
import network_002 as old
import network_003 as new
from test_network_002 import bases, b_inputs

torch=old.torch
HISTORY_KEYS=('query_id','history_bits','history_masks','history_id_codes',
    'history_age_seconds','history_present','history_dlc','metadata_only')
QUERY_KEYS=('field_codes','target_mask','alias_mask','current_bits','current_mask',
    'current_dlc','task_qualified')


class Network003Fixtures(unittest.TestCase):
    def pair(self):
        base,count=bases();base[1]=torch.linspace(-3,3,64)
        torch.manual_seed(42);bounded=old.ConditionNetwork(base,count,2)
        torch.manual_seed(42);unbounded=new.UnboundedConditionNetwork(base,count,2)
        return bounded,unbounded

    def test_only_query_source_change_is_removing_tanh(self):
        before=textwrap.dedent(inspect.getsource(old.ConditionNetwork.forward_queries))
        after=textwrap.dedent(inspect.getsource(new.UnboundedConditionNetwork.forward_queries))
        expected=before.replace('4*torch.tanh(self.head(torch.cat((query, current, history, modality[:, None].float()), dim=1)))',
            '4*self.head(torch.cat((query, current, history, modality[:, None].float()), dim=1))')
        self.assertNotEqual(before,expected)
        self.assertEqual(ast.dump(ast.parse(expected)),ast.dump(ast.parse(after)))
        self.assertIs(new.ChangeNetwork,old.ChangeNetwork)
        self.assertIs(new.UnboundedConditionNetwork.__init__,old.ConditionNetwork.__init__)
        self.assertIs(new.UnboundedConditionNetwork.encode_history,old.ConditionNetwork.encode_history)

    def test_exact_seeded_initialization_parameter_buffer_keys_and_shapes(self):
        bounded,unbounded=self.pair()
        self.assertEqual(list(bounded.state_dict()),list(unbounded.state_dict()))
        for name,value in bounded.state_dict().items():
            actual=unbounded.state_dict()[name]
            self.assertEqual(value.shape,actual.shape,name)
            self.assertTrue(torch.equal(value,actual),name)
        self.assertEqual(sum(p.numel() for p in bounded.parameters()),sum(p.numel() for p in unbounded.parameters()))

    def test_identical_z_and_declared_algebra_full_metadata_direct_shared(self):
        bounded,unbounded=self.pair();args=b_inputs(rows=2)
        args['metadata_only'][1]=True;args['history_bits'][0,1,7]=True
        for shared in (False,True):
            activations=[];outputs=[]
            for model in (bounded,unbounded):
                hook=model.head.register_forward_hook(lambda m,inputs,output:activations.append(output.detach().clone()))
                if shared:
                    state=model.encode_history(**{k:args[k] for k in HISTORY_KEYS})
                    output=model.forward_queries(state,torch.arange(2),**{k:args[k] for k in QUERY_KEYS})
                else:output=model(**args)
                hook.remove();outputs.append(output)
            self.assertTrue(torch.equal(activations[0],activations[1]))
            base=bounded.base_logits[args['query_id']]
            self.assertTrue(torch.equal(outputs[0]['logits'],base+4*torch.tanh(activations[0])))
            self.assertTrue(torch.equal(outputs[1]['logits'],base+4*activations[1]))
            for key in outputs[0]:
                if key!='logits':self.assertTrue(torch.equal(outputs[0][key],outputs[1][key]),key)

    def test_outside_bounded_range_expressibility_and_stable_finite_bce(self):
        bounded,unbounded=self.pair()
        # Manually assigned head parameters prove capacity only, not learned skill.
        for model in (bounded,unbounded):
            with torch.no_grad():
                model.head[2].weight.zero_();model.head[2].bias.fill_(1000)
                model.head[2].bias[12]=-1000
        args=b_inputs();prior=unbounded.base_logits[1]
        bound=bounded(**args)['logits'];actual=unbounded(**args)['logits']
        self.assertGreater(actual[0,0].item(),prior[0].item()+4)
        self.assertLess(actual[0,12].item(),prior[12].item()-4)
        self.assertLessEqual((bound-prior).abs().max().item(),4)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(actual,torch.zeros_like(actual))
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in unbounded.parameters()))
        # Exact discrete normalization for each finite single-bit Bernoulli.
        mass0=-torch.nn.functional.softplus(actual.detach())
        mass1=-torch.nn.functional.softplus(-actual.detach())
        torch.testing.assert_close(torch.logaddexp(mass0,mass1),torch.zeros_like(actual),atol=1e-7,rtol=0)

    def test_target_alias_and_whole_own_history_mutation_exclusions(self):
        _,model=self.pair();args=b_inputs(rows=2);args['metadata_only'][1]=True
        args['alias_mask'][:,8]=True
        changed=copy.deepcopy(args)
        changed['current_bits'][:,[12,8]]=~changed['current_bits'][:,[12,8]]
        changed['history_bits'][:,0]=True;changed['history_masks'][:,0]=False
        changed['history_age_seconds'][:,0]=99;changed['history_present'][:,0]=False
        changed['history_dlc'][:,0]=0;changed['history_id_codes'][:,0]=0
        before=model(**args);after=model(**changed)
        for key in before:self.assertTrue(torch.equal(before[key],after[key]),key)
        # Partial current DLC explicitly removes target rather than fabricating support.
        partial=copy.deepcopy(args);partial['current_dlc'][:]=1
        partial['current_mask'][:,8:]=False
        value=model(**partial)
        self.assertFalse(value['target_complete'].any());self.assertFalse(value['available'].any())

    def test_metadata_payload_exclusion_and_shared_cache_guards_inherited(self):
        _,model=self.pair();args=b_inputs();args['metadata_only'][:]=True
        changed=copy.deepcopy(args);changed['current_bits']=~changed['current_bits'];changed['history_bits']=~changed['history_bits']
        self.assertTrue(torch.equal(model(**args)['logits'],model(**changed)['logits']))
        state=model.encode_history(**{k:args[k] for k in HISTORY_KEYS})
        model.history_encoder[0].weight=torch.nn.Parameter(model.history_encoder[0].weight.detach().clone())
        with self.assertRaises(ValueError):
            model.forward_queries(state,torch.arange(1),**{k:args[k] for k in QUERY_KEYS})


if __name__=='__main__':unittest.main()
