"""
Enumerations of the chest conventions. The values are read from ChestConventions.xml, the same file that the C++ build
uses to generate its enumerations.
"""
import inspect
import xml.etree.ElementTree as et

from cip_python.common.paths import Paths


class Enum(object):
    @classmethod
    def elems_as_list(cls):
        """ Get a list of tuples (string, int) with all the elements
        Returns
        -------
        List of tuples (string, int)
        """
        return [i for i in inspect.getmembers(cls) if isinstance(i[1], int)]

    @classmethod
    def elems_as_dictionary(cls, key_is_integer=True):
        """  Return a dictionary with all the elems in the enum class
        Parameters
        ----------
        key_is_integer: if True, the key of the dictionary is the integer value. Otherwise, the key will be the string representation

        Examples
        -------
        ChestRegion.get_elems(key_is_integer=True) = {0:'UNDEFINEDREGION', 1:'WHOLELUNG', ... }
        ChestRegion.get_elems(key_is_integer=False) = {'UNDEFINEDREGION':0, 'WHOLELUNG':1, ... }

        Returns
        -------
        Dictionary with the values (see examples)
        """
        # Get just the "enum" elements of the class
        all_members = cls.elems_as_list()

        if key_is_integer:
            # dictionary int->string
            key = 1
            value = 0
        else:
            # dictionary string->int
            key = 0
            value = 1

        result = {}
        for elem in all_members:
            result[elem[key]] = elem[value]
        return result

    @classmethod
    def number_of_elems(cls):
        """ Get the total number of element in the class
        Returns
        -------
        int
        """
        return len(cls.elems_as_list())


def _build_enum(xml_root, name, nodes_query):
    """ Create a subclass of Enum with one int attribute per node
    Parameters
    ----------
    xml_root: root element of ChestConventions.xml
    name: name of the class
    nodes_query: path of the xml nodes. Each node has a Code (name of the attribute) and an Id (value)

    Returns
    -------
    Class
    """
    members = {node.find("Code").text: int(node.find("Id").text) for node in xml_root.findall(nodes_query)}
    members["__doc__"] = "Populated from {} in Resources/ChestConventions.xml".format(nodes_query)
    members["__module__"] = __name__
    return type(name, (Enum,), members)


_xml_root = et.parse(Paths.resources_file_path("ChestConventions.xml")).getroot()

#############################
# ENUMERATIONS
#############################
ChestRegion = _build_enum(_xml_root, "ChestRegion", "ChestRegions/ChestRegion")
ChestType = _build_enum(_xml_root, "ChestType", "ChestTypes/ChestType")
ImageFeature = _build_enum(_xml_root, "ImageFeature", "ImageFeatures/ImageFeature")
ReturnCode = _build_enum(_xml_root, "ReturnCode", "ReturnCodes/ReturnCode")
Plane = _build_enum(_xml_root, "Plane", "Planes/Plane")
