#!/usr/bin/env python3
import os

from cip_python.utils.tool_runner import run_tool


class ReadNRRDsWriteVTKModule:
    def __init__(self):
        self._cipBuildDirectory = None
        self._argumentList = []
        self._outputFileName = None

    def SetCIPBuildDirectory(self, dir):
        """Use the tools of this build instead of the ones in CIP_PATH and PATH"""
        self._cipBuildDirectory = dir

    def AddFileNameArrayNamePair(self, fileName, arrayName):
        self._argumentList += ["-i", fileName, "-a", arrayName]

    def SetOutputFileName(self, fileName):
        self._outputFileName = fileName

    def Execute(self):
        tool = "ReadNRRDsWriteVTK"
        if self._cipBuildDirectory:
            tool = os.path.join(self._cipBuildDirectory, "bin", tool)
        run_tool("{tool} {*pairs} -o {out}", tool=tool,
                 pairs=self._argumentList, out=self._outputFileName)
