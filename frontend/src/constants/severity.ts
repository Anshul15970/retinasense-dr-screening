export interface SeverityGradeMeta {
  id: number;
  label: string;
  shortCode: string;
  clinicalName: string;
  summary: string;
  researchContext: string;
  observationalNote: string;
  accentColor: string;
  softBg: string;
  borderColor: string;
  badgeText: string;
}

export const SEVERITY_GRADES: SeverityGradeMeta[] = [
  {
    id: 0,
    label: 'No DR',
    shortCode: 'Grade 0',
    clinicalName: 'No apparent diabetic retinopathy',
    summary: 'No visible signs of diabetic retinopathy',
    researchContext:
      'Retinal vasculature and macular appearance show no microaneurysms, hemorrhages, or exudative lesions detectable under standard fundus grading.',
    observationalNote: 'Routine periodic retinal monitoring as advised by a clinician.',
    accentColor: '#2D6A4F',
    softBg: '#EDF5F0',
    borderColor: '#BBD6C5',
    badgeText: '#1F4E3A',
  },
  {
    id: 1,
    label: 'Mild',
    shortCode: 'Grade 1',
    clinicalName: 'Mild non-proliferative diabetic retinopathy',
    summary: 'Mild non-proliferative diabetic retinopathy',
    researchContext:
      'Characterized in fundus grading by isolated microaneurysms—small focal outpouchings of retinal capillaries—without broader intraretinal hemorrhage.',
    observationalNote: 'Early vascular changes warrant closer ophthalmology follow-up.',
    accentColor: '#6B7F3A',
    softBg: '#F4F6EA',
    borderColor: '#D4DCB8',
    badgeText: '#4F5E29',
  },
  {
    id: 2,
    label: 'Moderate',
    shortCode: 'Grade 2',
    clinicalName: 'Moderate non-proliferative diabetic retinopathy',
    summary: 'Moderate non-proliferative diabetic retinopathy',
    researchContext:
      'Presents beyond isolated microaneurysms, potentially including intraretinal hemorrhages, hard exudates, or venous caliber irregularities below severe thresholds.',
    observationalNote: 'Intermediate non-proliferative stage requiring specialist evaluation.',
    accentColor: '#B07D2B',
    softBg: '#FAF3E7',
    borderColor: '#E5CFA7',
    badgeText: '#835B1B',
  },
  {
    id: 3,
    label: 'Severe',
    shortCode: 'Grade 3',
    clinicalName: 'Severe non-proliferative diabetic retinopathy',
    summary: 'Severe non-proliferative diabetic retinopathy',
    researchContext:
      'Marked by extensive intraretinal hemorrhages across retinal quadrants, venous beading, or intraretinal microvascular abnormalities indicating retinal ischemia.',
    observationalNote: 'Elevated progression risk; timely ophthalmological assessment advised.',
    accentColor: '#B85D3B',
    softBg: '#FAEEEA',
    borderColor: '#E8C0B2',
    badgeText: '#8D4226',
  },
  {
    id: 4,
    label: 'Proliferative',
    shortCode: 'Grade 4',
    clinicalName: 'Proliferative diabetic retinopathy',
    summary: 'Proliferative diabetic retinopathy',
    researchContext:
      'Advanced stage associated with neovascularization on the optic disc or retina, or vitreous/preretinal hemorrhage driven by sustained retinal hypoxia.',
    observationalNote: 'Advanced severity grade requiring prompt specialist clinical review.',
    accentColor: '#8E3B46',
    softBg: '#F8ECEE',
    borderColor: '#DFB6BC',
    badgeText: '#6F2A33',
  },
];

export function getSeverityMeta(classId: number): SeverityGradeMeta {
  return SEVERITY_GRADES[classId] ?? SEVERITY_GRADES[0];
}

export const MEDICAL_DISCLAIMER_TEXT =
  'This application is an AI-assisted research prototype designed to estimate diabetic retinopathy severity from retinal fundus images. Its predictions are not a substitute for professional ophthalmological examination, clinical judgment, or medical diagnosis.';
