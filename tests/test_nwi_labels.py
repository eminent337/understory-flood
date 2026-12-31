"""Unit tests for USFWS NWI Cowardin classification."""

from understory_flood.nwi_labels import classify_nwi_attribute


def test_cowardin_classification():
    assert classify_nwi_attribute("PFO1C") == 1
    assert classify_nwi_attribute("pfo1/3a") == 1
    assert classify_nwi_attribute("PSS1F") == 2
    assert classify_nwi_attribute("PEM1Ad") == 3
    assert classify_nwi_attribute("R2UBH") == 4
    assert classify_nwi_attribute("L1UBHh") == 4
    assert classify_nwi_attribute("PUBHx") == 4
    assert classify_nwi_attribute("E2EM1P") == 5
    assert classify_nwi_attribute(None) == 0
    assert classify_nwi_attribute("") == 0
