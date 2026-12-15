import numpy as np
from speaker_feedback.slide_analysis.stability import confirmed_cuts


def test_persistent_change_and_flash():
    a = np.zeros((180,320),np.float32)
    b = a.copy()
    b[10:80,30:150] = 1
    assert confirmed_cuts([a,a,b,a,a]) == []
    assert confirmed_cuts([a,a,b,b,a,a]) == [2,4]
    assert confirmed_cuts([a]*10) == []
