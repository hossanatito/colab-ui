"""The gcloud setup steps: what reaches the command line."""

import pytest

from colab_bridge.auth.gcloud_wizard import GcloudWizard


@pytest.mark.parametrize("bad", ["x&calc", "gc-labs-1 & del", "ab", "Upper-case-1", "ends-with-", "a\"b-cdef"])
def test_project_ids_that_could_reach_cmd_are_refused(bad):
    with pytest.raises(ValueError):
        GcloudWizard(gcloud="gcloud").steps(bad)


def test_real_project_ids_are_accepted():
    assert GcloudWizard(gcloud="gcloud").steps("gc-labs-4821")
    assert GcloudWizard(gcloud="gcloud").steps("example.com:my-project", create_project=False)
