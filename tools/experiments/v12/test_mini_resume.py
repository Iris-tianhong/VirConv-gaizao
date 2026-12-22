import unittest
from tools.train_kitti_mini2 import validate_resume_state
from .lr_schedule import cosine_learning_rate, schedule_settings

class ResumeTests(unittest.TestCase):
    def state(self):
        return dict(model_state={},optimizer_state={},epoch=12,it=3600,best_score=87.)
    def test_next_epoch_and_iteration(self):
        epoch,step=validate_resume_state(self.state(),300,60)
        self.assertEqual(epoch+1,13)
        self.assertEqual(step,3600)
        settings=schedule_settings('v10_cosine')
        self.assertNotEqual(cosine_learning_rate(step,300,60,settings),cosine_learning_rate(0,300,60,settings))
    def test_reject_batch_change_or_finished(self):
        with self.assertRaises(ValueError):validate_resume_state(self.state(),600,60)
        with self.assertRaises(ValueError):validate_resume_state(self.state(),300,12)
    def test_requires_optimizer(self):
        state=self.state();state['optimizer_state']=None
        with self.assertRaises(ValueError):validate_resume_state(state,300,60)

if __name__=='__main__':unittest.main()
