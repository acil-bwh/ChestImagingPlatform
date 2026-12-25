import os
import subprocess
import sys

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from cip_python.utils import anonymize_dicom

np.set_printoptions(precision = 3, suppress = True, threshold=1e6,
                    linewidth=200) 

def test_anonymize_dicom():
    anon_tags = [\
                 Tag(0x0008, 0x0014), # Instance Creator UID 
                 Tag(0x0008, 0x0018), # SOP Instance UID 
                 Tag(0x0008, 0x0050), # Accession Number 
                 Tag(0x0008, 0x0080), # Institution Name 
                 Tag(0x0008, 0x0081), # Institution Address
                 Tag(0x0008, 0x0090), # Referring Physician's Name
                 Tag(0x0008, 0x0092), # Referring Physician's Address 
                 Tag(0x0008, 0x0094), # Referring Physician's Telephone Numbers 
                 Tag(0x0008, 0x1010), # Station Name 
                 Tag(0x0008, 0x1030), # Study Description 
                 Tag(0x0008, 0x103E), # Series Description 
                 Tag(0x0008, 0x1040), # Institutional Department Name 
                 Tag(0x0008, 0x1048), # Physician(s) of Record 
                 Tag(0x0008, 0x1050), # Performing Physicians' Name 
                 Tag(0x0008, 0x1060), # Name of Physician(s) Reading Study 
                 Tag(0x0008, 0x1070), # Operators' Name 
                 Tag(0x0008, 0x1080), # Admitting Diagnoses Description 
                 Tag(0x0008, 0x1155), # Referenced SOP Instance UID 
                 Tag(0x0008, 0x2111), # Derivation Description 
                 Tag(0x0010, 0x0010), # Patient's Name 
                 Tag(0x0010, 0x0020), # Patient ID 
                 Tag(0x0010, 0x0030), # Patient's Birth Date 
                 Tag(0x0010, 0x0032), # Patient's Birth Time 
                 Tag(0x0010, 0x0040), # Patient's Sex 
                 Tag(0x0010, 0x1000), # Other Patient Ids 
                 Tag(0x0010, 0x1001), # Other Patient Names 
                 Tag(0x0010, 0x1010), # Patient's Age 
                 Tag(0x0010, 0x1020), # Patient's Size 
                 Tag(0x0010, 0x1030), # Patient's Weight 
                 Tag(0x0010, 0x1090), # Medical Record Locator 
                 Tag(0x0010, 0x2160), # Ethnic Group 
                 Tag(0x0010, 0x2180), # Occupation 
                 Tag(0x0010, 0x21B0), # Additional Patient's History 
                 Tag(0x0010, 0x4000), # Patient Comments 
                 Tag(0x0018, 0x1000), # Device Serial Number 
                 Tag(0x0018, 0x1030), # Protocol Name 
                 Tag(0x0020, 0x000D), # Study Instance UID 
                 Tag(0x0020, 0x000E), # Series Instance UID 
                 Tag(0x0020, 0x0010), # Study ID 
                 Tag(0x0020, 0x0052), # Frame of Reference UID 
                 Tag(0x0020, 0x0200), # Synchronization Frame of Reference UID 
                 Tag(0x0020, 0x4000), # Image Comments 
                 Tag(0x0040, 0x0275), # Request Attributes Sequence 
                 Tag(0x0040, 0xA124), # UID 
                 Tag(0x0040, 0xA730), # Content Sequence 
                 Tag(0x0088, 0x0140), # Storage Media File-set UID 
                 Tag(0x3006, 0x0024), # Referenced Frame of Reference UID 
                 Tag(0x3006, 0x00C2)] # Related Frame of Reference UID 

    ds = Dataset()
    if hasattr(ds, 'AddNew'): 
        ds.AddNew(Tag(0x0008, 0x0018), 'dicom.UID.UID', 'TestAnonymization')
        ds.AddNew(Tag(0x0008, 0x0080), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0008, 0x0081), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0008, 0x1010), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0008, 0x1030), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0008, 0x103e), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0010, 0x0010), 'dicom.valuerep.PersonName', 'TestAnonymization')
        ds.AddNew(Tag(0x0010, 0x0020), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0010, 0x0040), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0010, 0x1010), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0018, 0x1000), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0018, 0x1030), 'str', 'TestAnonymization')
        ds.AddNew(Tag(0x0020, 0x000d), 'dicom.UID.UID', 'TestAnonymization')
        ds.AddNew(Tag(0x0020, 0x000e), 'dicom.UID.UID', 'TestAnonymization')
        ds.AddNew(Tag(0x0020, 0x0052), 'dicom.UID.UID', 'TestAnonymization')
        ds.AddNew(Tag(0x0020, 0x4000), 'str', 'TestAnonymization')
    else:
        ds.add_new(Tag(0x0008, 0x0018), 'dicom.UID.UID', 'TestAnonymization')
        ds.add_new(Tag(0x0008, 0x0080), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0008, 0x0081), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0008, 0x1010), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0008, 0x1030), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0008, 0x103e), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0010, 0x0010), 'dicom.valuerep.PersonName', 'TestAnonymization')
        ds.add_new(Tag(0x0010, 0x0020), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0010, 0x0040), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0010, 0x1010), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0018, 0x1000), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0018, 0x1030), 'str', 'TestAnonymization')
        ds.add_new(Tag(0x0020, 0x000d), 'dicom.UID.UID', 'TestAnonymization')
        ds.add_new(Tag(0x0020, 0x000e), 'dicom.UID.UID', 'TestAnonymization')
        ds.add_new(Tag(0x0020, 0x0052), 'dicom.UID.UID', 'TestAnonymization')
        ds.add_new(Tag(0x0020, 0x4000), 'str', 'TestAnonymization')        

    anonymize_dicom(ds)

    keys = ds.keys()
    for t in anon_tags:
        if t in keys:
            assert ds[t].value == 'Anonymized' or ds[t].value == '', \
                'Dicom not anonymized'


SECRET = 'SECRET'
SECRET_DATE = '20010203'


def write_dicom_file(file_name):
    """Write an image with information of the patient in several places"""
    uid = generate_uid()
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = uid
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = uid
    ds.SeriesInstanceUID = uid
    ds.PatientName = SECRET
    ds.PatientID = SECRET
    ds.PatientAge = '050Y'
    ds.PatientWeight = 70
    ds.OtherPatientNames = [SECRET, SECRET]
    ds.PatientAddress = SECRET
    ds.ScheduledPerformingPhysicianName = SECRET
    ds.PatientBirthDate = SECRET_DATE
    ds.StudyDate = SECRET_DATE
    ds.AcquisitionDate = SECRET_DATE
    ds.AcquisitionDateTime = SECRET_DATE + '101112'
    ds.StudyTime = '101112'
    reference = Dataset()
    reference.ReferencedSOPInstanceUID = uid
    reference.StudyDate = SECRET_DATE
    reference.PatientName = SECRET
    reference.add_new(Tag(0x0009, 0x0010), 'LO', SECRET)
    ds.ReferencedImageSequence = Sequence([reference])
    ds.add_new(Tag(0x0009, 0x0010), 'LO', SECRET)
    ds.add_new(Tag(0x0009, 0x1001), 'LO', SECRET)
    ds.Modality = 'CT'
    ds.ConvolutionKernel = 'B31f'
    ds.Rows, ds.Columns = 2, 2
    ds.PixelSpacing = [0.5, 0.5]
    ds.BitsAllocated = 16
    ds.PixelData = np.arange(4, dtype='uint16').tobytes()
    ds.save_as(file_name, enforce_file_format=True)
    return uid


def check_anonymized(file_name, uid):
    with open(file_name, 'rb') as f:
        content = f.read()
    for value in (SECRET, SECRET_DATE, '101112', uid, '050Y'):
        assert value.encode() not in content

    ds = pydicom.dcmread(file_name)
    assert ds.PatientName == 'Anonymized'
    assert not ds.StudyDate
    assert not any(element.tag.is_private for element in ds.iterall())

    # The information of the image is still there
    assert ds.Modality == 'CT'
    assert ds.ConvolutionKernel == 'B31f'
    assert ds.PixelSpacing == [0.5, 0.5]
    assert ds.PixelData == np.arange(4, dtype='uint16').tobytes()


def run_script(*args):
    subprocess.run([sys.executable, '-m', 'cip_python.utils.anonymize_dicom',
                    *args], check=True)


@pytest.mark.parametrize('overwrite', [False, True])
def test_anonymize_file(tmp_path, overwrite):
    in_file = str(tmp_path / 'in.dcm')
    out_file = in_file if overwrite else str(tmp_path / 'out.dcm')
    uid = write_dicom_file(in_file)
    with open(in_file, 'rb') as f:
        original = f.read()

    run_script('--in_im', in_file,
               *([] if overwrite else ['--out_im', out_file]))

    check_anonymized(out_file, uid)
    if not overwrite:
        with open(in_file, 'rb') as f:
            assert f.read() == original


@pytest.mark.parametrize('overwrite', [False, True])
def test_anonymize_directory(tmp_path, overwrite):
    in_dir = tmp_path / 'in'
    out_dir = in_dir if overwrite else tmp_path / 'out'
    in_dir.mkdir()
    out_dir.mkdir(exist_ok=True)
    uids = {name: write_dicom_file(str(in_dir / name)) for name in 'ab'}

    run_script('--in_dir', str(in_dir),
               *([] if overwrite else ['--out_dir', str(out_dir)]))

    assert sorted(os.listdir(out_dir)) == ['a', 'b']
    for name, uid in uids.items():
        check_anonymized(str(out_dir / name), uid)
