#!/bin/bash -e

# Publishes @pixeltable/sdk VERSION to npm, from the checkout that `make release` tagged vVERSION and published to PyPI.
# The SDK's `npx pxt` installs exactly pixeltable==VERSION, so it is published after Pixeltable, at the same version.
#
#   scripts/release-typescript-sdk.sh VERSION
#
# Needs Node.js 22.18 or later, a Python with this checkout's Pixeltable (the build generates the SDK's function
# wrappers from it), and an npm login with the right to publish @pixeltable/sdk.

VERSION="$1"
if [ -z "$VERSION" ]; then
  echo "Usage: scripts/release-typescript-sdk.sh VERSION"
  exit 1
fi

cd "$(dirname "$0")/../packages/typescript-sdk"

if ! npm whoami > /dev/null 2>&1; then
  echo "npm has no login with the right to publish @pixeltable/sdk; run \`npm login\`, then run this script again."
  exit 1
fi

if [ -n "$(npm view "@pixeltable/sdk@$VERSION" version 2> /dev/null)" ]; then
  echo "@pixeltable/sdk $VERSION is on npm already."
  exit 0
fi

# the version is set for the build only; package.json in git keeps its placeholder
trap 'git checkout -- package.json package-lock.json' EXIT
npm ci --ignore-scripts --no-audit --no-fund
npm version "$VERSION" --no-git-tag-version --allow-same-version
npm run build
npm test

echo ""
echo "This will publish @pixeltable/sdk $VERSION to npm. Enter to confirm; Ctrl-C to abort."
read
npm publish --access public
