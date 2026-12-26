import os
import subprocess
import sys

import pytest

from cube_dance.awake import screen_on


def test_the_screen_is_let_go_again_even_after_a_crash():
    with pytest.raises(RuntimeError), screen_on():
        raise RuntimeError("stop")
    with screen_on():
        pass


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the Mac's list of what keeps it awake")
def test_the_mac_screen_stays_on_only_while_open():
    def held():
        out = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True).stdout
        return f"on behalf of Process ID {os.getpid()}\n" in out and "PreventUserIdleDisplaySleep named" in out

    import time

    with screen_on():
        until = time.monotonic() + 5
        while not held() and time.monotonic() < until:
            time.sleep(.05)
        assert held()
    assert not held()
