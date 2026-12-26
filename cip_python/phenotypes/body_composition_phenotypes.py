import numpy as np
from optparse import OptionParser
from cip_python.input_output import ImageReaderWriter
from cip_python.phenotypes import Phenotypes
from cip_python.common import ChestConventions
from cip_python.utils import (IntensityHistogram, LabelHistograms,
                              RegionTypeParser)

class BodyCompositionPhenotypes(Phenotypes):
    """General purpose class for generating body composition-based phenotypes.

    The user can specify chest regions, chest types, or region-type pairs over
    which to compute the phenotypes. Otherwise, the phenotypes will be computed
    over all structures in the specified labelmap. The following phenotypes are
    computed using the 'execute' method:
    'AxialCSA': Axial cross-sectional area
    'CoronalCSA': Coronal cross-sectional area
    'SagittalCSA': Sagittal cross-sectional area
    'HUMean': Mean value of the structure's HU values
    'HUStd': Standard deviation of the structure's HU values
    'HUKurtosis': Kurtosis of the structure's HU values. Fisher's definition is
    used, meaning that normal distribution has kurtosis of 0. The calculation
    is corrected for statistical bias.
    'HUSkewness': Skewness of the structure's HU values. The calculation is
    corrected for statistical bias.
    'HUMode': Mode of the structure's HU values
    'HUMedian': Median of the structure's HU values
    'HUMin': Min HU value for the structure
    'HUMax': Max HU value for the structure

    The following set of phenotypes are identical to the above except that
    computation is isolated to the HU interval [-50, 90]. These phenotypes are
    capture lean muscle information and only have meaning for muscle structures.
    'leanAxialCSA': Axial cross-sectional area 
    'leanCoronalCSA': Coronoal cross-sectional area
    'leanSagittalCSA': Sagitall cross-sectional area
    'leanHUMean': Mean value of the structure's HU values
    'leanHUStd': Standard deviation of the structure's HU values
    'leanHUKurtosis': Kurtosis of the structure's HU values. Fisher's definition is
    used, meaning that normal distribution has kurtosis of 0. The calculation
    is corrected for statistical bias.
    'leanHUSkewness': Skewness of the structure's HU values. The calculation is
    corrected for statistical bias.
    'leanHUMode': Mode of the structure's HU values
    'leanHUMedian': Median of the structure's HU values
    'leanHUMin': Min HU value for the structure
    'leanHUMax': Max HU value for the structure

    Parameters
    ----------
    chest_regions : array, shape ( R ), optional
        Array of integers, with each element in the interval [0, 255],
        indicating the chest regions over which to compute the phenotypes.

    chest_types : array, shape ( T ), optional
        Array of integers, with each element in the interval [0, 255],
        indicating the chest types over which to compute the phenotypes.

    pairs : array, shape ( P, 2 ), optional
        Array of chest-region chest-type pairs over which to compute the
        phenotypes. The first column indicates the chest region, and the
        second column indicates the chest type. Each element should be in the
        interal [0, 255].

    pheno_names : list of strings, optional
        Names of phenotypes to compute. These names must conform to the
        accepted phenotype names, listed above. If none are given, all
        will be computed.
    """
    def __init__(self, chest_regions=None, chest_types=None, pairs=None,
                 pheno_names=None):
        self._set_structures(chest_regions, chest_types, pairs)
        self.requested_pheno_names = pheno_names

        Phenotypes.__init__(self)    

    def declare_pheno_names(self):
        """Creates the names of the phenotypes to compute

        Returns
        -------
        names : list of strings
            Phenotype names
        """
        names = ['AxialCSA', 'CoronalCSA', 'SagittalCSA', 'HUMean', 'HUStd',
                 'HUKurtosis', 'HUSkewness', 'HUMode', 'HUMedian', 'HUMin',
                 'HUMax', 'leanAxialCSA', 'leanCoronalCSA', 'leanSagittalCSA',
                 'leanHUMean', 'leanHUStd', 'leanHUKurtosis', 'leanHUSkewness',
                 'leanHUMode', 'leanHUMedian', 'leanHUMin', 'leanHUMax']
        
        return names

    def get_cid(self):
        """Get the case ID (CID)

        Returns
        -------
        cid : string
            The case ID (CID)
        """
        return self.cid_

    def execute(self, ct, lm, cid, spacing, chest_regions=None,
                chest_types=None, pairs=None, pheno_names=None):
        """Compute the phenotypes for the specified structures for the
        specified threshold values.

        The following values are computed for the specified structures.
        'AxialCSA': Axial cross-sectional area
        'CoronalCSA': Coronoal cross-sectional area
        'SagittalCSA': Sagitall cross-sectional area        
        'HUMean': Mean value of the structure's HU values
        'HUStd': Standard deviation of the structure's HU values
        'HUKurtosis': Kurtosis of the structure's HU values. Fisher's definition
        is used, meaning that normal distribution has kurtosis of 0. The
        calculation is corrected for statistical bias.
        'HUSkewness': Skewness of the structure's HU values. The calculation is
        corrected for statistical bias.
        'HUMode': Mode of the structure's HU values
        'HUMedian': Median of the structure's HU values
        'HUMin': Min HU value for the structure
        'HUMax': Max HU value for the structure

        The following set of phenotypes are identical to the above except that
        computation is isolated to the HU interval [-50, 90]. These phenotypes
        are capture lean muscle information and only have meaning for muscle
        structures.
        'leanAxialCSA': Axial cross-sectional area 
        'leanCoronalCSA': Coronoal cross-sectional area
        'leanSagittalCSA': Sagitall cross-sectional area
        'leanHUMean': Mean value of the structure's HU values
        'leanHUStd': Standard deviation of the structure's HU values
        'leanHUKurtosis': Kurtosis of the structure's HU values. Fisher's
        definition is used, meaning that normal distribution has kurtosis of 0.
        The calculation is corrected for statistical bias.
        'leanHUSkewness': Skewness of the structure's HU values. The calculation
        is corrected for statistical bias.
        'leanHUMode': Mode of the structure's HU values
        'leanHUMedian': Median of the structure's HU values
        'leanHUMin': Min HU value for the structure
        'leanHUMax': Max HU value for the structure

        Parameters
        ----------
        ct : array, shape ( X, Y, Z )
            The 3D CT image array

        lm : array, shape ( X, Y, Z )
            The 3D label map array

        cid : string
            Case ID

        spacing : array, shape ( 3 )
            The x, y, and z spacing, respectively, of the CT volume
            
        chest_regions : array, shape ( R ), optional
            Array of integers, with each element in the interval [0, 255],
            indicating the chest regions over which to compute the LAA. If none
            specified, the chest regions specified in the class constructor
            will be used. If chest regions, chest types, and chest pairs are
            left unspecified both here and in the constructor, then the
            complete set of entities found in the label map will be used.

        chest_types : array, shape ( T ), optional
            Array of integers, with each element in the interval [0, 255],
            indicating the chest types over which to compute the LAA. If none
            specified, the chest types specified in the class constructor
            will be used. If chest regions, chest types, and chest pairs are
            left unspecified both here and in the constructor, then the
            complete set of entities found in the label map will be used.

        pairs : array, shape ( P, 2 ), optional
            Array of chest-region chest-type pairs over which to compute the
            LAA. The first column indicates the chest region, and the second
            column indicates the chest type. Each element should be in the
            interal [0, 255]. If none specified, the pairs specified in the
            class constructor will be used. If chest regions, chest types, and
            chest pairs are left unspecified both here and in the constructor,
            then the complete set of entities found in the label map will be
            used.

        pheno_names : list of strings, optional
            Names of phenotypes to compute. These names must conform to the
            accepted phenotype names, listed above. If none are given, all
            will be computed. Specified names given here will take precedence
            over any specified in the constructor.

        Returns
        -------
        df : pandas dataframe
            Dataframe containing info about machine, run time, and chest region
            chest type phenotype quantities.         
        """
        assert len(ct.shape) == len(lm.shape), \
            "CT and label map are not the same dimension"    

        dim = len(ct.shape)
        for i in range(0, dim):
            assert ct.shape[0] == lm.shape[0], \
                "Disagreement in CT and label map dimension"

        assert type(cid) == str, "cid must be a string"
        self.cid_ = cid
        self._spacing = spacing

        phenos_to_compute = self.pheno_names_
        if pheno_names is not None:
            phenos_to_compute = pheno_names
        elif self.requested_pheno_names is not None:
            phenos_to_compute = self.requested_pheno_names

        rs = None
        ts = None
        ps = None
        if chest_regions is not None:
            rs = chest_regions
        elif self.chest_regions_ is not None:
            rs = self.chest_regions_
        if chest_types is not None:
            ts = chest_types
        elif self.chest_types_ is not None:
            ts = self.chest_types_
        if pairs is not None:
            ps = pairs
        elif self.pairs_ is not None:
            ps = self.pairs_

        parser = RegionTypeParser(lm)
        if rs is None and ts is None and ps is None:
            rs = parser.get_all_chest_regions()
            ts = parser.get_chest_types()
            ps = parser.get_all_pairs()

        # The histograms of all the structures come from a single pass over
        # the images
        histograms = LabelHistograms(lm, ct)

        # Now compute the phenotypes and populate the data frame
        c = ChestConventions()
        if rs is not None:
            for r in rs:
                if r != 0:
                    self._add_phenos(
                        histograms.select(parser.get_labels(chest_region=r)),
                        c.GetChestRegionName(r), c.GetChestWildCardName(),
                        phenos_to_compute)
        if ts is not None:
            for t in ts:
                if t != 0:
                    self._add_phenos(
                        histograms.select(parser.get_labels(chest_type=t)),
                        c.GetChestWildCardName(), c.GetChestTypeName(t),
                        phenos_to_compute)
        if ps is not None:
            for p in ps:
                if not (p[0] == 0 and p[1] == 0):
                    self._add_phenos(
                        histograms.select(parser.get_labels(
                            chest_region=p[0], chest_type=p[1])),
                        c.GetChestRegionName(p[0]), c.GetChestTypeName(p[1]),
                        phenos_to_compute)

        return self._df

    def add_pheno_group(self, ct, mask, chest_region, chest_type, pheno_name):
        """For a given mask, this function computes all phenotypes corresponding
        to the masked structure and adds them to the dataframe with the
        'add_pheno' method

        Parameters
        ----------
        ct : array, shape ( X, Y, Z )
            The 3D CT image array

        mask : boolean array, shape ( X, Y, Z )
            Boolean mask where True values indicate presence of the structure
            of interest

        chest_region : string
            Name of the chest region in the (region, type) key used to populate
            the dataframe

        chest_type : string
            Name of the chest region in the (region, type) key used to populate
            the dataframe

        pheno_name : string
            Name of the phenotype used to populate the dataframe
        """
        self._add_pheno_of_histogram(
            IntensityHistogram.from_voxels(ct[mask]), chest_region, chest_type,
            pheno_name)

    def _add_phenos(self, histogram, chest_region, chest_type,
                    phenos_to_compute):
        """Add the phenotypes of a structure to the dataframe, given the
        histogram of its voxels."""
        lean_histogram = histogram.select(
            np.logical_and(histogram.values >= -50, histogram.values <= 90))
        for n in phenos_to_compute:
            self._add_pheno_of_histogram(
                lean_histogram if 'lean' in n else histogram, chest_region,
                chest_type, n)

    def _add_pheno_of_histogram(self, histogram, chest_region, chest_type,
                                pheno_name):
        """Compute a phenotype from the histogram of the voxels, and add it to
        the dataframe."""
        assert pheno_name in self.pheno_names_, "Invalid phenotype name"

        name = pheno_name.replace('lean', '')
        spacing = self._spacing
        pheno_val = None
        if name == 'AxialCSA':
            pheno_val = spacing[0]*spacing[1]*histogram.count
        elif name == 'CoronalCSA':
            pheno_val = spacing[0]*spacing[2]*histogram.count
        elif name == 'SagittalCSA':
            pheno_val = spacing[1]*spacing[2]*histogram.count
        elif name.startswith('HU') and histogram.count > 0:
            pheno_val = {'HUMean': histogram.mean, 'HUStd': histogram.std,
                         'HUKurtosis': histogram.kurtosis,
                         'HUSkewness': histogram.skewness,
                         'HUMode': histogram.mode,
                         'HUMedian': histogram.median, 'HUMin': histogram.min,
                         'HUMax': histogram.max}[name]()

        if pheno_val is not None:
            self.add_pheno([chest_region, chest_type], pheno_name, pheno_val)

if __name__ == "__main__":
    desc = """Generates body composition phenotypes given input CT and label \
    map data"""
    
    parser = OptionParser(description=desc)
    parser.add_option('--in_ct',
                      help='Input CT file', dest='in_ct', metavar='<string>',
                      default=None)
    parser.add_option('--in_lm',
                      help='Input label map containing structures of interest',
                      dest='in_lm', metavar='<string>', default=None)
    parser.add_option('--out_csv',
                      help='Output csv file in which to store the computed \
                      dataframe', dest='out_csv', metavar='<string>',
                      default=None)
    parser.add_option('--cid',
                      help='The case ID', dest='cid', metavar='<string>',
                      default=None)    
    parser.add_option('--pheno_names',
                      help='Comma separated list of phenotype value names to \
                      compute.', dest='pheno_names', metavar='<string>',
                      default=None)     

    (options, args) = parser.parse_args()

    image_io = ImageReaderWriter()

    lm, lm_header = image_io.read_in_numpy(options.in_lm)
    ct, ct_header = image_io.read_in_numpy(options.in_ct)

    # spacing = np.zeros(3)
    # spacing[0] = ct_header['space directions'][0][0]
    # spacing[1] = ct_header['space directions'][1][1]
    # spacing[2] = ct_header['space directions'][2][2]
    spacing = lm_header['spacing']

    pheno_names = None
    if options.pheno_names is not None:
        pheno_names = options.pheno_names.split(',')
    
    bc_pheno = BodyCompositionPhenotypes()    
    df = bc_pheno.execute(ct, lm, options.cid, spacing, pheno_names=pheno_names)
    
    if options.out_csv is not None:
        if pheno_names is None:
            df.to_csv(options.out_csv, index=False)
        else:
            cols = bc_pheno.static_names_handler_.keys()        
            for p in pheno_names:
                cols.append(p)
            for k in bc_pheno.key_names_:
                cols.append(k)        
            df[cols].to_csv(options.out_csv, index=False)
