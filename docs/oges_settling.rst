OGES controller adapters
========================

``controllers/oges.py`` loads nominal dynamics, converts the state/reference
frames, and calls the Namor OGES controller API. Namor's ``manipulator_policy``
returns the complete arm/grasper command: the four modeled joints use the
bounded CLF law and the grasper uses bounded PD. Its CLF diagnostics cover the
four modeled joints.

``controllers/dr_oges.py`` uses the same nominal call, consumes native observer
residuals, and calls Namor's DRCLFOGES projection API. Missing, stale, duplicate,
reset or model-incompatible observations cannot supply residual evidence.
With inactive residual evidence, the command equals nominal OGES.

The adapters contain no load adaptation, observer-tracking learning,
post-control filter, custom projection metric or separate diagnostics publisher.
Weights, effort limits and shared nominal-model selection remain explicit.
The controller algorithms live in Namor; these adapters do not reimplement them.

Controller ownership
--------------------

* OGES and DR-OGES laws: Namor (``controls/clf_udwadia_koganti.py``,
  ``controls/geometric.py``, ``namor/controls/dr_clf_oges.py``).
* Vehicle PID, inverse dynamics and SMC: diff_uv (``diffUV/controller.py``),
  loaded by SimLab as exported CasADi functions.
* Arm PID, inverse dynamics and SMC, including grasper effort:
  Floating-KinDyn-Graph (``system/controllers.py``), likewise exported.
* SimLab: ROS inputs, coordinate conversion, nominal-model data, controller
  configuration, controller-state storage and API calls. Controller defaults
  come from ``resource/controller_profiles/*.yaml`` through
  ``controller_profiles.py``.
