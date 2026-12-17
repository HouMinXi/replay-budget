import { Plugin } from "@opencode/plugin"
import { registerTurnCap, type TurnCapContext } from "./plugin.ts"

export default Plugin.define({
  id: "turn-cap",
  async setup(ctx) {
    const registration = await registerTurnCap(ctx as unknown as TurnCapContext, ctx.options)
    return () => registration.dispose()
  },
})
