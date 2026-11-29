import { Suspense } from "react";
import { connection } from "next/server";
import Lab from "./lab";
async function ConnectedLab() {
  await connection();
  const endpoint = (
    process.env.STEER_WS_URL || "ws://127.0.0.1:8000/ws"
  ).replace(/\/ws$/, "/lab");
  return <Lab endpoint={endpoint} />;
}
export default function Page() {
  return (
    <Suspense
      fallback={
        <main>
          <h1>Compare conversation paths.</h1>
          <p>Loading the local lab…</p>
        </main>
      }
    >
      <ConnectedLab />
    </Suspense>
  );
}
