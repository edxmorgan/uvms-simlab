import copy
import json

import trimesh

from simlab.obstacle_editor import ObstacleEditor, load_mesh_catalog


def test_mesh_catalog_and_scale_keep_visual_collision_alignment(tmp_path):
    mesh = tmp_path / 'animal.stl'
    trimesh.creation.box().export(mesh)
    path = tmp_path / 'catalog.json'
    path.write_text(json.dumps({'Animal': {'collision_mesh_resource': mesh.as_uri(),
        'collision_mesh_scale': [2., 1., .5], 'visual_dimensions': [4., 2., 1.]}}))
    catalog = load_mesh_catalog(path)
    editor = ObstacleEditor.__new__(ObstacleEditor)
    editor.draft = copy.deepcopy(catalog['Animal'])
    editor.draft.pose.position.x = 7.
    editor.draft.twist.linear.y = .2
    editor._render = lambda: None
    editor._mesh(catalog['Animal'])
    assert editor.draft.pose.position.x == 7.
    assert editor.draft.twist.linear.y == .2
    editor._size(1.)
    assert list(editor.draft.collision_mesh_scale) == [1., .5, .25]
    assert list(editor.draft.visual_dimensions) == [2., 1., .5]
    assert list(catalog['Animal'].collision_mesh_scale) == [2., 1., .5]
