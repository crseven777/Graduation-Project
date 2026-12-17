"""Fixed-camera RGB observations. Select MUJOCO_GL before importing MuJoCo."""
import mujoco


class RGBCamera:
    def __init__(self, model, config):
        if config["modality"] != "rgb":
            raise ValueError("Expected RGB camera")
        self.camera_id = model.camera(config["name"]).id
        if "multisample_samples" in config:
            model.vis.quality.offsamples = config["multisample_samples"]
        self.renderer = mujoco.Renderer(model, height=config["height"], width=config["width"])
        for key, flag in (("render_shadows", mujoco.mjtRndFlag.mjRND_SHADOW),
                          ("render_reflections", mujoco.mjtRndFlag.mjRND_REFLECTION)):
            if key in config:
                self.renderer.scene.flags[flag] = config[key]

    def render(self, data):
        """Return a fresh H x W x 3 uint8 RGB frame."""
        self.renderer.update_scene(data, camera=self.camera_id)
        return self.renderer.render()

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
