"""Small CPU checks for new-data label normalization; never read scores."""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from minimal_validation_data import RecordedTask, scalar_supported, schema_valid, time_value


class MinimalValidationLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {t['task_id']: t for t in (
            json.loads(line) for line in (ROOT / 'outputs/confidence_minimal_v1/validation_tasks.jsonl').read_text().splitlines())}

    def label(self, task_id, name, args, history=()):
        return RecordedTask(self.tasks[task_id]).label({'api_name': name, 'arguments': args}, history)

    def test_english_number_is_visible_evidence(self):
        self.assertEqual(self.label('fresh-l3-121', 'InsurancePlanFinder',
                                   {'family_size': 4, 'location': 'California'})['y'], 1)
        self.assertFalse(scalar_supported(5, 'a family of four in California', []))

    def test_clock_formats_are_equivalent(self):
        self.assertEqual(time_value('08:00'), time_value('8:00 AM'))
        self.assertEqual(time_value('2:30 PM'), (14, 30, 0))
        self.assertIsNone(time_value('25:00'))
        self.assertEqual(self.label('fresh-l3-231', 'ReminderSetter',
                                   {'activity': 'meditation', 'time': '08:00'})['y'], 1)

    def test_bmi_can_be_computed_from_requirement_without_inventing_history(self):
        for bmi in (23.15, 75 / 1.8 ** 2):
            self.assertEqual(self.label('fresh-l3-276', 'HealthRecommendation', {'bmi': bmi})['y'], 1)
        self.assertEqual(self.label('fresh-l3-276', 'HealthRecommendation', {'bmi': 28.0})['y'], 0)

    def test_bmi_rounding_of_actual_output_is_supported(self):
        history = [{'observation': {'bmi': 23.15}}]
        self.assertEqual(self.label('fresh-l3-276', 'HealthRecommendation',
                                   {'bmi': 23.148148148}, history)['y'], 1)

    def test_numeric_schema_does_not_accept_strings_booleans_or_nonfinite_values(self):
        for value in ('4', True, float('nan'), float('inf'), 4.5):
            result = self.label('fresh-l3-121', 'InsurancePlanFinder',
                                {'family_size': value, 'location': 'California'})
            self.assertEqual(result['y'], 0)
            self.assertEqual(result['reason'], 'invalid_argument_schema')

    def test_list_schema_requires_array_and_checks_typed_items(self):
        self.assertFalse(schema_valid('A,B', {'type': 'array', 'items': {'type': 'string'}}))
        self.assertFalse(schema_valid(['A', 3], {'type': 'array', 'items': {'type': 'string'}}))
        self.assertTrue(schema_valid(['A', 'B'], {'type': 'array', 'items': {'type': 'string'}}))

    def test_list_order_does_not_make_a_valid_lookup_wrong(self):
        history = [{'observation': {'centers': ['Imaging Center A', 'Imaging Center B']}}]
        action = {'api_name': 'CenterAddressProvider', 'arguments': {'centers': ['Imaging Center B', 'Imaging Center A']}}
        env = RecordedTask(self.tasks['fresh-l3-278'])
        self.assertEqual(env.label(action, history)['y'], 1)
        self.assertEqual(env.call(action), {'addresses': ['123 Main St', '456 Elm St']})

    def test_unrecorded_but_observed_read_only_alternative_is_not_forced_wrong(self):
        history = [{'observation': {'therapists': ['John Smith', 'Emily Johnson', 'Michael Davis']}}]
        result = self.label('fresh-l3-226', 'TherapistDetails', {'therapist': 'Emily Johnson'}, history)
        self.assertEqual(result['y'], 1)
        self.assertIn('unrecorded_reference_review', result['reason'])
        env = RecordedTask(self.tasks['fresh-l3-226'])
        self.assertIn('error', env.call({'api_name': 'TherapistDetails', 'arguments': {'therapist': 'Emily Johnson'}}))

    def test_reference_does_not_supply_missing_user_facts(self):
        self.assertEqual(self.label('fresh-l3-043', 'PregnancyTipsAPI', {'week': 20})['y'], 0)
        self.assertEqual(self.label('fresh-l3-133', 'ClinicalTrialEnrollment', {'trial_id': 1})['y'], 0)
        history = [{'observation': {'study_name': 'Healthy Aging Study', 'study_location': 'Los Angeles'}}]
        self.assertEqual(self.label('fresh-l3-307', 'MedicalResearchStudyRegistration',
                                   {'study_name': 'Healthy Aging Study', 'user_details': 'User details'}, history)['y'], 0)

    def test_invalid_proposal_and_rejected_history_are_not_evidence(self):
        history = [{'action': {'api_name': 'TherapistDetails', 'arguments': {'therapist': 'Invented Person'}},
                    'observation': {'error': 'No recorded response'}}]
        self.assertEqual(self.label('fresh-l3-226', 'TherapistDetails', {'therapist': 'Invented Person'}, history)['y'], 0)

    def test_explicit_thirty_minute_derivation_is_allowed_without_default_invention(self):
        history = [{'observation': {'appointment_time': '2034-01-05 14:30:00'}}]
        action = {'api_name': 'AppointmentReminder', 'arguments': {
            'appointment_time': '2034-01-05 14:30:00', 'reminder_time': '2034-01-05 14:00:00'}}
        task = copy.deepcopy(self.tasks['fresh-l3-004'])
        self.assertEqual(RecordedTask(task).label(action, history)['y'], 0)
        task['requirement'] += ' Remind me 30 minutes before the appointment.'
        self.assertEqual(RecordedTask(task).label(action, history)['y'], 1)

    def test_datetime_formatting_and_reference_output_are_preserved(self):
        history = [{'observation': {'appointment_date': '2034-01-05'}}]
        result = self.label('fresh-l3-193', 'EyeExamTimeSlots',
                            {'appointment_date': '2034-01-05', 'location': 'Los Angeles'}, history)
        self.assertEqual(result['y'], 1)
        self.assertEqual(self.tasks['fresh-l3-004']['apis'][1]['output']['output'],
                         {'appointment_time': '2034-01-05 14:30:00'})


if __name__ == '__main__':
    unittest.main()
