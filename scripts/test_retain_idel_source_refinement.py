"""Keep original IDEL physical/end/controller scope intact during source refinement."""
from pathlib import Path
import unittest
from retain_idel_source_refinement import cards,engine


class OriginalScope(unittest.TestCase):
    def setUp(self):
        self.original=Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad').read_text()
        self.factor=.00703125
        self.edited=cards(self.original)
        for key in ['/DT','/DT/BRICK/CST/0','/DT/SHELL/CST','/DT/SH_3N/CST','/DT/INTER/DEL','/DT/INTER/CST']:
            target=0. if key=='/DT' else 1e-10 if key=='/DT/INTER/DEL' else 1e-12
            self.edited[key]=[f'{self.factor} {target}']
        self.edited['/TFILE/4']=['1e-5']

    def text(self):return '\n'.join(k+'\n'+'\n'.join(v) for k,v in self.edited.items())+'\n'

    def test_only_declared_numerical_refinements_are_allowed(self):
        engine(self.original,self.text(),self.factor)

    def test_denser_output_changes_no_physical_or_numerical_controls(self):
        self.edited['/TFILE/4']=['1e-12']
        engine(self.original,self.text(),self.factor,output_interval=1e-12)
        with self.assertRaises(ValueError):engine(self.original,self.text(),self.factor)
        for interval in [0.,-1.,1e-4,float('nan')]:
            with self.assertRaises(ValueError):engine(self.original,self.text(),self.factor,output_interval=interval)

    def test_shortened_original_duration_rejected(self):
        self.edited['/RUN/IDEL8/1']=['0.01']
        with self.assertRaisesRegex(ValueError,'physical/control'):engine(self.original,self.text(),self.factor)

    def test_changed_contact_deletion_or_cst_floor_rejected(self):
        self.edited['/DT/INTER/DEL']=[f'{self.factor} 1e-12']
        with self.assertRaisesRegex(ValueError,'numerical refinement'):engine(self.original,self.text(),self.factor)
        self.setUp();self.edited['/DT/SHELL/CST']=[f'{self.factor} 1e-6']
        with self.assertRaisesRegex(ValueError,'numerical refinement'):engine(self.original,self.text(),self.factor)

    def test_changed_original_engine_scope_rejected(self):
        del self.edited['/RBODY/ON']
        with self.assertRaisesRegex(ValueError,'card scope'):engine(self.original,self.text(),self.factor)


if __name__=='__main__':unittest.main()
