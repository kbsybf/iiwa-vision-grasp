"""Offline checks: no camera or robot needed."""
import unittest,tempfile,json
from pathlib import Path
import cv2
import numpy as np
from calibration_core import robot_matrix,transform,solve_samples,detect,write_json,solve_session

class CalibrationTests(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(42)
        X=robot_matrix([650,-200,1100,15,-30,175],'mm','deg')
        Y=robot_matrix([30,20,140,5,12,-8],'mm','deg')
        samples=[]
        for i in range(28):
            G=robot_matrix([*rng.uniform(-400,400,3),*rng.uniform(-65,65,3)],'mm','deg')
            C=np.linalg.inv(X)@G@Y
            samples.append({'sample_id':str(i),'split':'train' if i<23 else 'validation','T_world_end':G.tolist(),'T_camera_board':C.tolist()})
        return X,Y,samples,{'cols':8,'rows':5,'square_mm':20}
    def test_recover_external_camera(self):
        X,Y,s,settings=self.data(); result=solve_samples(s,settings)
        np.testing.assert_allclose(result['T_world_camera'],X,atol=1e-7)
        np.testing.assert_allclose(result['T_end_board'],Y,atol=1e-7)
        self.assertEqual(result['status'],'validation_consistent')
    def test_units_and_euler(self):
        a=robot_matrix([100,200,300,90,0,0],'mm','deg')
        b=robot_matrix([.1,.2,.3,np.pi/2,0,0],'m','rad')
        np.testing.assert_allclose(a,b,atol=1e-10)
        np.testing.assert_allclose(a[:3,:3]@[1,0,0],[0,1,0],atol=1e-10)
    def test_validation_detects_bad_pair(self):
        _,_,s,settings=self.data(); s[-1]['T_world_end'][0][3]+=100
        r=solve_samples(s,settings)
        self.assertEqual(r['status'],'provisional_needs_validation')
        self.assertGreater(r['validation']['max_corner_error_mm'],90)
    def test_degenerate_motion_rejected(self):
        _,_,s,settings=self.data()
        for sample in s: sample['T_world_end']=np.eye(4).tolist()
        with self.assertRaises(ValueError): solve_samples(s,settings)
    def test_chessboard_pnp(self):
        settings={'cols':8,'rows':5,'square_mm':20}
        image=np.full((640,900,3),255,np.uint8)
        for y in range(6):
            for x in range(9):
                if (x+y)%2==0: image[140+y*50:140+(y+1)*50,200+x*50:200+(x+1)*50]=0
        K=[[1000,0,450],[0,1000,320],[0,0,1]]
        result,overlay=detect(image,{'width':900,'height':640,'K':K,'dist':[0]*5},settings)
        self.assertLess(result['reprojection_rmse_px'],.1)
        self.assertAlmostEqual(result['T_camera_board'][2][3],400,delta=2)
    def test_session_round_trip(self):
        X,_,samples,settings=self.data()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); write_json(p/'session.json',settings)
            for s in samples:
                s['calibration']={'width':640,'height':480,'K':[[500,0,320],[0,500,240],[0,0,1]],'dist':[0]*5}
                folder=p/'samples'/s['sample_id']; folder.mkdir(parents=True); write_json(folder/'sample.json',s)
            np.testing.assert_allclose(solve_session(p)['T_world_camera'],X,atol=1e-7)

if __name__=='__main__': unittest.main(verbosity=2)
