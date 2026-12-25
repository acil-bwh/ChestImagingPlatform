import os
from os import listdir
from os.path import isfile, join, isdir
from optparse import OptionParser
import pydicom as dicom
from pydicom.tag import Tag

def anonymize_dicom(ds):
    """Anonymizes a dicom dataset in place. A value of 'Anonymized' is set for
    all tags that take a string-type entry. Other tags are set to empty
    entries. The same is done with the names of people and the data elements
    inside sequences. All the dates and times are set to empty entries, and
    the private tags are removed.

    The text in the pixels of the image is not modified.

    Parameters
    ----------
    ds : dicom dataset
        Dataset as returned from a pydicom.dcmread call

    References
    ----------
    For a description of the tags that are anonymized, see:
    ftp://medical.nema.org/medical/dicom/final/sup55_ft.pdf
    """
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
                 Tag(0x0010, 0x1040), # Patient's Address
                 Tag(0x0010, 0x1090), # Medical Record Locator 
                 Tag(0x0010, 0x2154), # Patient's Telephone Numbers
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

    ds.remove_private_tags()

    # iterall includes the data elements inside sequences. The list is needed
    # because some of those sequences are emptied.
    for element in list(ds.iterall()):
        if element.VR in ('DA', 'DT', 'TM'):
            element.value = ''
        elif element.tag in anon_tags or element.VR == 'PN':
            if isinstance(element.value, (str, dicom.valuerep.PersonName)):
                element.value = 'Anonymized'
            else:
                element.value = ''

    # The header of the file has a copy of the SOP Instance UID
    file_meta = getattr(ds, 'file_meta', None)
    if file_meta is not None:
        file_meta.remove_private_tags()
        if 'MediaStorageSOPInstanceUID' in file_meta:
            file_meta.MediaStorageSOPInstanceUID = 'Anonymized'


def anonymize_dicom_file(in_file, out_file):
    """Anonymizes a dicom file.

    Parameters
    ----------
    in_file : string
        Dicom file to read

    out_file : string
        File to write. It can be the same as in_file.
    """
    ds = dicom.dcmread(in_file)
    anonymize_dicom(ds)

    # An error while writing must not damage a file that already exists
    tmp_file = out_file + '.tmp'
    try:
        dicom.dcmwrite(tmp_file, ds)
        os.replace(tmp_file, out_file)
    finally:
        if isfile(tmp_file):
            os.remove(tmp_file)

if __name__ == "__main__":
    desc = """Anonymize a dicom image or all dicom images within a directory"""
    
    parser = OptionParser(description=desc)
    parser.add_option('--in_im',\
                      help='Input dicom image',\
                      dest='in_im', metavar='<string>', default=None)
    parser.add_option('--out_im',\
                      help='Output dicom image. If none specified, the input \
                      file name will be used as the output file name',\
                      dest='out_im', metavar='<string>', default=None)
    parser.add_option('--in_dir',\
                      help='Input dicom directory. All dicom images inside \
                      this directory will be anonymized. It is assumed that \
                      all files inside this directory are dicom files.',\
                      dest='in_dir', metavar='<string>', default=None)
    parser.add_option('--out_dir',\
                      help='Output dicom directory. If none specified, the input \
                      directory be used as the output directory, overwriting \
                      the dicom images that were read from the directory.',\
                      dest='out_dir', metavar='<string>', default=None)    

    (options, args) = parser.parse_args()

    if options.in_im is not None:
        assert isfile(options.in_im), 'File does not exist'
        out_im = options.in_im if options.out_im is None else options.out_im
        anonymize_dicom_file(options.in_im, out_im)

    if options.in_dir is not None:
        assert isdir(options.in_dir), 'Directory does not exist'
        out_dir = options.in_dir if options.out_dir is None else options.out_dir
        assert isdir(out_dir), 'Directory does not exist'
        files = [f for f in listdir(options.in_dir) if \
                 isfile(join(options.in_dir, f))]
        for f in files:
            anonymize_dicom_file(join(options.in_dir, f), join(out_dir, f))
