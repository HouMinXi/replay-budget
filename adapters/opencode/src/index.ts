import { Plugin } from "@opencode/plugin"
import { registerTurnCap, type TurnCapContext } from "./plugin.ts"

export default Plugin.define({
  id: "turn-cap",
  setup(ctx) {
    return registerTurnCap(ctx as unknown as TurnCapContext, ctx.options)
  },
})
