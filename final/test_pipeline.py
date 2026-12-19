import unittest
import numpy as np
import pandas as pd
import analysis_pipeline as p

class TestPipeline(unittest.TestCase):
    def test_split(self):
        counts=pd.Series([p.split_of(i) for i in range(92)]).value_counts().to_dict()
        self.assertEqual(counts,{'train':49,'test':17,'val':16,'buffer':10})
    def test_glcm_constant(self):
        x=np.ones((4,4));m=np.ones_like(x,dtype=bool)
        z=p.glcm(x,m,0,1)
        np.testing.assert_allclose(z[[0,1,2,3,4,6,7]],[0,0,1,1,1,0,1]);self.assertTrue(np.isnan(z[5]))
    def test_glcm_masked(self):
        x=np.array([[0,.9,1.],[.4,.2,.8]])
        m=np.array([[True,True,False],[False,False,False]])
        z=p.glcm(x,m,0,1,L=2,d=1,details=True)
        np.testing.assert_allclose(z[0,[0,1,2,3,4,6,7]],[1,1,.5,np.sqrt(.5),.5,1,.5])
        self.assertTrue(np.isnan(z[1:]).all())
    def test_vote_no_decision(self):
        f=pd.DataFrame([dict(method='A',sequence='01',frame=i,split='test',label=0) for i in range(3)])
        v=pd.DataFrame([dict(method='A',sequence='01',frame=0,split='test',prediction=0,d0=1,d1=2),dict(method='A',sequence='01',frame=0,split='test',prediction=1,d0=3,d1=1),
                        dict(method='A',sequence='01',frame=1,split='test',prediction=0,d0=1,d1=1),dict(method='A',sequence='01',frame=1,split='test',prediction=1,d0=1,d1=1)])
        z=p.frame_vote(f,v,'D16',16)
        self.assertEqual(z.prediction.tolist(),[1,0,-1])
    def test_metrics_abstention(self):
        q=pd.DataFrame({'label':[0,0,1,1],'prediction':[0,-1,1,-1]})
        m=p.metrics(q);self.assertEqual(m['balanced_accuracy'],.5);self.assertEqual(m['coverage'],.5);self.assertAlmostEqual(m['f1'],2/3)
    def test_pixels_and_scope(self):
        a=np.array([[1,1],[0,0]],bool);b=np.array([[1,0],[1,0]],bool)
        s=p.score_pixels(a,b);self.assertEqual(s['dice'],.5);self.assertAlmostEqual(s['iou'],1/3)
        gt=np.array([[1,0],[0,0]]);tra=np.array([[4,0],[0,7]])
        self.assertFalse(p.gt_scope(gt,tra))
        self.assertTrue(p.gt_scope(gt,np.array([[9,0],[0,0]])))
    def test_clean(self):
        a=np.zeros((30,30),bool);a[2:14,2:14]=1;a[25,25]=1
        self.assertEqual(int(p.clean(a).max()),1)
    def test_fit_train_only(self):
        train=pd.DataFrame({'label':[0,0,1,1],'x':[0.,1.,4.,5.],'y':[1.,2.,4.,5.],'constant':[2]*4})
        fit=p.fit_transform(train,['x','y','constant'],'test','A')
        self.assertNotIn('constant',fit['valid'])
        self.assertEqual(fit['med']['x'],2.5)
        query=pd.DataFrame({'x':[100.,np.nan]})
        self.assertEqual(p.get_X(query,['x'],fit)[1,0],0.)
if __name__=='__main__':unittest.main()
